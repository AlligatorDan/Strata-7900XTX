# Strata-7900XTX (`q4-turbo-gfx1100`)

RX 7900 XTX (`gfx1100` / RDNA3 Wave32, 24 GiB VRAM) + Ryzen 9 9900X (`~64 GB/s` DDR5, 64 GiB RAM, Windows 11 ROCm / TheRock HIP WDDM) optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (synced through **`v0.2.47` / Engine `0.1.99`** + audited PRs `#12355`, `#12485`, `#12510`, `#12532`, `#12542`, `#12660`, `#12694`), covering three native `gfx1100` engines on one branch:

1. **Mistral 5 NemoChonk-Nano-95B-A7B MXFP4 (`strata-nemochonk` + `ncx` HIP runtime, Phase 13–14 + `0.1.99` Track A/B/C)** — 512K context, 4-slot hybrid Solo-MTP + Continuous Batching, Track A **`ShadowCodec` line-number-stripped suffix drafter** (`+34.1%` on code rewrites: `112.2 → 150.4 tok/s`, peak `157.4`), **`STRATA_NC_COPY_STREAM_PRIO=1` + `GPU_MAX_HW_QUEUES=8`** (`+6.1%` solo prose `T=0.7` `96.7 → 102.6 tok/s`, `B=4` `192.6` / peak `195.6 tok/s`, `5,928` / peak `6,076 tok/s` `B=4` Shared PP), **Phase 14 opt-in zero-copy pinned host expert DMA (`STRATA_NC_PIN_EXPERTS=1`, `0` default; `STRATA_NC_DECODE_PROMO_CAP=1..28`, `d0552558a`)** (`+8.83%` all / `+8.91%` warm solo MTP `97.87 → 106.51 tok/s`, `+5.66%` warm `B=4` `188.19 → 198.84 tok/s` / peak `202.35`, pooled pure-C++ isolation `+4.65%` warm `p≈0.01`, `64/64` top-1 FP32 KLD parity across 8 pairs), adapter-wide `nc_win_hip_wddm.cpp` Windows WDDM guard (`3,584 MiB` margin preventing `286 tok/s` WDDM paging collapse → `~3,000 tok/s`), `64×262K` full-vocab FP32 `mean_kl = 1.64e-6` (`64/64` top-1, within single-repeat baseline envelope `1.21e-6`), plus `ncx` HIP runtime with PR `#12485` Wave32 `permlane16` DPP shuffles (`ncx_hip_dpp_test` `0/4096` max, `0/131072` FWHT, `6/6` zero-spill).
2. **Meta Muse-Glimmer 1.5 30B (`strata-glimmer`, `v0.2.47` / `0.1.99` + `gfx1100` Phases G1–G4 + Sprints A–H + Waves 1–2 + Pi-Harness Caching + Lossless Tile-Repack `a3582cad9` + Lossless Prefill Stack `9b11dace1` + PR `#12510`/`#12542`)** — 100% VRAM-resident 30B dense + batched/stochastic DFlash-2 at **512K context** (`q4_1` global / `q8_0` SWA, zero WDDM spill via direct-on-load `RP_Q8_T16` + `RP_T16_*` coalesced 16-row tile repacking [`-138.8 MiB` net VRAM on `IQ3_S`, dynamic raw-GGUF eviction fallback] + default-ON `0-ULP` prefill stack [`88 MiB` L3 single-panel tile pool, fused RMSNorm→BF16, dual `4096+512` fused QKV, fail-closed `64×64` small-grid & `256×128` 8-wave BF16 WMMA] + `GLIMMER_WDDM_CHUNK_CAP` & 768 MiB `bitplane_head` guard + D3DKMT guard + 12 GiB Tier-1 RAM KV swap with 64 MiB async pinned staging ring + multimodal RAM/disk image cache + PR `#12542` aspect-ratio `projected_rows` + PR `#12510` Z1 idle-warmup guard): preserves 100% of `9b11dace1`/`a3582cad9` speed across `v0.2.47` (`1,667.5 tok/s` Solo PP12.2K, `570.6 tok/s` bit-exact code rewrite, `4,414.3 tok/s` `B=8` Shared PP, `425.4 tok/s` `B=8` decode `p50=59.5`) with **`768/768` bitwise-identical FP32 full-vocab (`202,048`) logit rows (`KL=0.000e+00`, `12/12` greedy exact)**, `37/37` HIP unit tests, and `0` scratch/spills. See [docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md](docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md).
3. **Qwen4-35B-A3B (`strata` `q4_lite`, Pure `Q6_K` Head, Lossless `STRATA_HC_Q8=0` BF16, Engine `0.1.99` Track C)** — 100% lossless **5-slot (`B=5`)** 256K elastic INT8 KV (`10,240/10,240` experts VRAM-resident, `2,863–2,921 MiB` post-load free VRAM clearing the Windows WDDM `~2.8 GiB` cliff), Track C **`native_h11p_kernel` (`IQ3_S`/`IQ4_XS` FP16 WMMA prefill, `51/51` zero-spill)** + **HIP Zero-Loan Tail Arena** (`0` expert evictions, `0` post-cache `cudaMalloc`s) + upstream `A24.8` (`#11074`) co-read `kv_stage_to` OOB fix + Windows WDDM multi-super-chunk `layer-major` guard (`STRATA_LM_HIP_MULTI_SUPER=1` overrides): **`7,594.4 tok/s` `P=1` Solo PP14K (`+176.5%` / `2.76×` vs `0.1.96`)**, **`202.6 tok/s` `P=1` Prose `T=0.6` (`+4.2%`)**, **`4,226.0 tok/s` `B=5` Shared-14K PP (`+203.9%` / `3.04×` vs `base B=5`)**, **`1,454.3 tok/s` `B=5` Diverse-3.5K PP (`+14.1%`)**, and **`328.6 tok/s` `B=5` Decode (`p50=69.4`, `min=66.3`, `5.4–5.7 s` co-read)**, with `8/8` top-1 agreement (`1.43e-4` 5-long-prompt shared top-20 KL vs `40/40 int8`, `0` non-finite).

## Branch Layout

- `q4-turbo-gfx1100` *(sole default branch)* — Unified RX 7900 XTX (`gfx1100`) branch synced to **`v0.2.47` / Engine `0.1.99`** (`b2516196e`, Astra `max` `PASS` signed off) + NemoChonk Phase 14 (`d0552558a`, Opus 5.6 `max` `PASS` signed off): Mistral 5 NemoChonk Phase 13–14 + Track A/B/C (`ShadowCodec`, `nc_win_hip_wddm.cpp`, `STRATA_NC_COPY_STREAM_PRIO=1`, opt-in `STRATA_NC_PIN_EXPERTS=1` zero-copy pinned host expert DMA + `STRATA_NC_DECODE_PROMO_CAP=1..28`, `ncx` PR `#12485` DPP shuffles), Meta Muse-Glimmer 1.5 (`v0.2.47` + `a3582cad9` + `9b11dace1` + PR `#12510`/`#12542`), Qwen4 `0.1.99` (`q4_lite` + Track C `native_h11p_kernel` `IQ3_S`/`IQ4_XS` + HIP zero-loan tail arena + `A24.8` co-read `kv_stage` fix + Windows WDDM `lm_prepare` guard + `B=5` lossless config), opt-in periodic-tail switches (`STRATA_SUFFIX_PERIODIC`, `GLIMMER_SUFFIX_PERIODIC`), opt-in AVX-512 CPU offload paths, opt-in shell/read-only/OpenCode loop guards, and SSD-swap stack.

## Key Additions Over `upstream/main`

All fork optimizations are strictly **opt-in via environment variables or CLI flags**; leaving them unset preserves upstream behavior (verified 256/256 bit-exact on deterministic runs).

### Decode Kernels (`gfx1100` / RDNA3 Wave32)
- **Wide Wave32 MMVQ & PLE Fused Postops (`STRATA_RDNA_MMVQ_WIDE=3`, `STRATA_RDNA_IQ4XS_V2=2`, `STRATA_DF_PLE=1`, `STRATA_PLE_FUSE4=1`)** (`engine/src/kernels/cuda/rdna_mmvq.cu`, `engine/src/kernels/cuda/native_ple_postops.cu`) — Wide RDNA3 Wave32 GEMV (`-0.25 ms/w @ T=4`), fused decode PLE (`-0.25 ms/w hc0`), and PR `#8894` 4-row fused PLE postops (`128/128` bit-exact).
- **Wave32 GDN `a/b`, `BV=8` Recurrence & Fused QKV+Z (`STRATA_GDN_AB_HIP=2`, `STRATA_GDN_BV8=2`, `STRATA_FUSE_CONVAB=1`, `STRATA_GDN_PAIR_QKVZ=1`, `STRATA_GDN_OUT_NORM_128=1`)** (`engine/src/kernels/cuda/verify_kernels.cu`, `engine/src/kernels/cuda/native_mmvq.cu`, `engine/src/core/verify.cpp`) — 4-warp/row vectorized GDN `a/b` (`2.0×` @ `T=4`, `4.1×` @ `T=8`), 512-CTA single-wave `BV=8` recurrence with 0 `__syncthreads()` (`-17%` @ `T=4`, `-27%` @ `T=8`), plus PR `#8894` fused QKV+Z MMVQ and Wave32 DPP 128-thread output norm (`256/256` bit-exact).
- **Low-VGPR HC `Q8_0` Down & LDS-Fused HC Up (`STRATA_HC_Q8=1`, `STRATA_GR_DOWN_HIP=2`, `STRATA_GR_UP_HIP=5`)** (`engine/src/kernels/cuda/fused_gr.cu`) — Eliminates `540 B/thread` private scratch spill in `hc_down` (`-91 µs @ T4`, `-294 µs @ T8`), paired with Wave32 LDS-fused `hc_up` (`128/128` bit-exact).
- **Vectorized 4-Wave Router, Wave32 DPP Top-K & 8-Lane `IQ3_S` Experts (`STRATA_ROUTER_HIP=1`, `STRATA_ROUTER_TOPK_FAST=1`, `STRATA_VK_DPP=1`, `STRATA_EXPERT_GFX11=3`, `STRATA_SH9_HIP=2`)** (`engine/src/kernels/cuda/native_bf16.cu`, `engine/src/kernels/cuda/verify_kernels.cu`, `engine/src/kernels/cuda/iq_kernels.cu`, `engine/src/kernels/cuda/moe_sh9_q4.cuh`) — `uint4` BF16 router GEMV, RDNA3 DPP (`permlanex16`/`update_dpp`) router top-k/plan/argmax, 8-lane sub-warp `IQ3_S` expert down (`-93 µs @ T4`, `-255 µs @ T8`), and Wave32 shared expert kernels.
- **Pure `Q6_K` LM Head Default (`STRATA_HEAD_Q4=0`, recommended) + Opt-In `Q4_0` LM Head (`STRATA_HEAD_Q4=1`)** (`engine/src/core/native_head.cpp`, `engine/src/kernels/cuda/rdna_mmvq.cu`) — Pure `Q6_K` avoids requantization and lifts 386-item accuracy by `+1.04 pp` (`93.26%` vs `92.23%`) with zero reasoning loops; `STRATA_HEAD_Q4=1` remains opt-in for `+125 MiB` VRAM headroom.
- **Fused MTP `1207` Pipeline & Fast Sampler (`STRATA_MTP_FUSE_PICK_HIP=1`, `STRATA_MTP_SH9=1`, `STRATA_MTP_Q8_PACK=1`, `STRATA_MTP_GREEDY_BURST=1`, `STRATA_MULTI_BLOCK_ARGMAX=1`, `STRATA_VERIFY_ASYNC_SAMPLE=1`, `STRATA_SAMPLER_FAST=1`, `STRATA_TOPK_WIDE_V2=2048`, `STRATA_TOPK_WIDE_V2_DEC=1`)** (`engine/src/core/mtp.cpp`, `engine/src/core/verify.cpp`, `engine/src/kernels/cuda/sampler.cu`).
- **PR `#8894` Wave32 Verify-Window Suite (`439bfb2cd`)** — Full opt-in port (`GDN_PAIR_QKVZ`, `ROUTER_TOPK_FAST`, `GDN_OUT_NORM_128`, `VK_DPP`, `GR_EXACT_V2`, `QSA_ATTN_V3`, `ROUTER_FUSED_PLAN`). Head-to-head fixed-`T=4` ablation proved our Waves 8–12 kernels already beat `GR_EXACT_V2`, `MMVF_WAVE`, `QSA_ATTN_V3`, `GDN_STEP_V3_W32`, and `ROUTER_FUSED_V3/V4`; only the 4 strictly 0-ULP additive winners (`GDN_PAIR_QKVZ`, `ROUTER_TOPK_FAST`, `GDN_OUT_NORM_128`, `VK_DPP`) are enabled in the recommended config (`-0.02 to -0.07 ms/window`, `256/256` bit-exact).

### Prefill, Memory Compaction & DFlash-2 Fixes (`gfx1100`)
- **Compacted 16K Prefill Workspace (`--prefill 16384`, `STRATA_PF_COMPACT=1`, `STRATA_PF_R_BF16=1`, `STRATA_PF_HC_REGION=1`, `STRATA_PF_GDN_F16=1`, `STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_HC_UPMIX_XN=1`, `STRATA_PA_PAIR=1`, `STRATA_PF_WDDM_YIELD=20`)** (`engine/src/prefill/prefill.cpp`, `engine/src/prefill/kernels.cu`, `engine/src/prefill/wmma_gemm.cu`) — Shrinks `pf=16384` workspace from `4.46 GiB → 2.09 GiB` (`-2.37 GiB`, `32/32` bit-exact), delivers **8,625 tok/s** at 16K and **7,838 tok/s** at 250K (stock 360W PPT), and yields cleanly on Windows to prevent 2s WDDM TDR timeouts with 0% overhead.
- **Pool-16 QSA Select & WMMA Indexer (`STRATA_SELECT_POOL16=1`, `STRATA_SCORES_WMMA=2`, `STRATA_SELECT_F16=4`, `STRATA_GDN_CHUNKED=3`, `STRATA_PF_HCDOWN=2`, `STRATA_PREFILL_WARM_Q4=1`, `STRATA_PREFILL_RING=16`)** (`engine/src/kernels/cuda/qsa_select.cu`, `engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/kernels/cuda/native_qsa_indexer.cu`) — Cuts 181K QSA selection by `-289 ms` (`1.40 GB` exact parity).
- **Zero-Eviction 256K Elastic INT8 KV (`--kv int8 --kv-grow`, `STRATA_KV_GROW_FLOOR=10240`)** — Starts at `16K` KV cells (`0.21 GiB`) and grows through `254K+` (`2.75 GiB`) with **0 expert evictions** (`10,240/10,240` GPU-resident, `+1.9 GiB` VRAM headroom), preserving the zero-doorbell HIP graph through 250K context (`+47%` to `+58%` decode at 181K).
- **Custom `q4_lite` hipBLASLt Tuning Table** ([terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt](terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt)) — `gfx1100` ROCm `100500` tuning table covering all `q4_lite` GEMM shapes (`N=2048`, `FF=512`, `C=8192`).
- **DFlash-2 Reliability Fixes (`97559a22b`, `187b4be46`)** — Fixed `STRATA_PF_COMPACT` BF16 residual aliasing with `--draft-tap block-input`, added `STRATA_DRAFT_CONF` env fallback, and fixed an OOB FP32 write into the FP16 KV ring in `Dflash2Drafter::rebuild_ring()` (`STRATA_DF2_KV_F16=1`) that caused post-restore collapse.

### Multi-Slot Batching, Layer-Major Coalesced Prefill & Windows SSD-Swap (`gfx1100`)
- **6-Slot HIP Batched Decode, In-Slot Follow-Up Reads & Wide T=9..16 Kernels (`STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_BATCH_HIP_GROUPS=1`, `STRATA_BATCH_SHARE_ROPE=1`, `STRATA_SLOT_SLIM=1`, `STRATA_KV_SHORT_FAST=1`, `STRATA_SLOT_READ=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_MTP_FUSED=1`, `STRATA_BATCH_ASYNC_COMMIT=1`, `STRATA_BATCH_MTP_DYNAMIC=2`, `STRATA_BATCH_MTP_SFX=1`, `STRATA_ROUTER_HIP_WIDE=1`, `STRATA_QSA_ATTN_BATCH64=1`, `STRATA_ATTN_MERGE_V2=1`, `STRATA_ATTN_V3_SLOTS=1`, `STRATA_PAIR2_WIDE_HIP=1`, `STRATA_RDNA_Q80_PAIR_WIDE=1`, `STRATA_GR_WIDE_HIP=2`)** — Eliminates RDNA3 `T=9..16` batched decode cliffs with opt-in wide HIP kernels, slim slot sessions (`-432.3 MiB` across 6 slots), in-slot follow-up reads (`0.3 ms` setup without pausing active slots), batch layer-commit, MTP pick skip, dynamic multi-draft, and batch suffix.
- **Layer-Major Coalesced Prefill & LCP Prefix Sharing (`STRATA_LM_HIP=1`, `STRATA_COALESCE_LCP=1`, `STRATA_PREFILL_LM_TOKENS=16384`, `STRATA_COALESCE_PREFILL=6`, `STRATA_COALESCE_TOKENS=524288`, `STRATA_COALESCE_DELTA_BUDGET=1`, `STRATA_COALESCE_MIN_REQS=2`, `STRATA_COALESCE_BURST_MS=500`, `STRATA_COALESCE_WAIT_MS=150`, `STRATA_COALESCE_SOLO_WAIT_MS=100`)** — Ports `Prefill::run_multi` to HIP with Windows WDDM headroom (`960 MiB` super-chunk floor; capping `STRATA_PREFILL_LM_TOKENS=16384` keeps every super-chunk `<= ~460 MiB` so Windows WDDM never spills multi-prompt bursts to RAM), KV prefetch, warm follower-slot LCP preservation, and delta-budget coalescing (`31,001 tok/s` effective prefill on `6×16K` shared agent prompts).
- **Windows Segment Pool & Direct KV DMA (`STRATA_PARK_SEGPOOL_MIB=1024`, `STRATA_PARK_ASYNC=0`, `STRATA_KV_HOST_DMA=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_ARENA_PIN_GIB=none`)** — `WindowsSegmentPoolOs` backing for parked conversation segments plus host-DMA KV transfers and compacted PLE copies.

### Serve Reliability, Loop Guards, Suffix V3 & Upstream PRs
- **Serve Reliability Fixes (`bdf4d2be1`, `0eea10dfe`)** — Integrates `a16119dac`, `#8073`, `#8249` + `@Keoian`, `#8268`, `#8679`, `#8215`, `#9089`, `#9051`, `#9052`, `#6315`, `#9103`, `#9105` (tool-call envelope handling, `tool_name_case: "fold"`, `</think>` quote parsing, bare reasoning call extraction, tool markup retry, SSE nodelay burst, and `reasoning_loop_recovery: "wrap"`).
- **Opt-In Agent Loop & OpenCode Idle Guards (`terminal/serve/tool_loop_guards.py`)** — Off by default (byte-identical default path). Enable via `"shell_loop_feedback": true` (`STRATA_SHELL_LOOP_FEEDBACK=1`) to warn on 3 consecutive copies of a shell command/sequence (period 1–16, normalizing `/tmp/` numbering with backoff) **or** 3 consecutive identical read-only inspection calls (`grep`/`grep_search`/`ripgrep`, `read`/`read_file`, `glob`/`find_by_name`, `list`/`list_dir`), and `"opencode_idle_guard": true` (`STRATA_OPENCODE_IDLE_GUARD=1`) to catch repeated OpenCode `execute` literal-string return loops (warning at 3 calls, one-turn tool cutoff at 4+ calls for both pending background jobs and repeated completion markers).
- **Lossless Engine PR Integrations (`b9369a908`, `3164e1e29` + prior)** — Includes `#9012+V3`, `#9072`, `#6813`, `#9216`, `#9088`, `5173db096`, `#9187` (deterministic epilogue), `#8979` (sparse `SuffixDrafter::reset()`), `#8725` (`STRATA_SUFFIX_V3=1`), `#8570`, `#8873`, `#8976`, `#8212`, `#8399`, `#7936` (opt-in `STRATA_MTP_DROP_TAIL`), `#8894` (`STRATA_PLE_FUSE4=1` + Wave32 verify kernels), plus earlier `#8562`, `#8563`, `#8469`, `#8603`, `#8480`, `#8683`, `#8610`, `#8628`, `#7858`, `#8604`, `#7353`, `#7842`, `#7896`, `#8346`, `#8430`, `#8432`, `#8433`, `#8528`.
- **SSD Conversation Tier Streaming (`STRATA_SPILL_STREAM=1`)** — Streams parked conversations directly to SSD without a host copy and restores cleanly under RAM pressure.

### Selective Upstream Integrations (Waves A–D) & Opt-In AVX-512 Paths
- **AVX-512 CPU+GPU Offload & Wide IQ (`513ce8c89`)** — Strictly opt-in CPU+GPU head split (`STRATA_CPU_HEAD_*`), QSA miss offload (`STRATA_CPU_QSA_MISS`), wide AVX-512 IQ kernels (`STRATA_IQ512_WIDE_CPU`), and resident CPU prefill (`STRATA_PF_CPU_RESIDENT`).
- **Wave A Serve Reliability, Cache Preservation & CLI (`6f457d7f0`)** — Upstream serve reliability, conversation cache preservation, and CLI fixes.
- **Wave B Engine Bugfixes, Lossless VRAM Wins & SSD Spill Hardening (`c862512bb`)** — Upstream engine correctness fixes, lossless VRAM savings, and SSD spill hardening.
- **Wave C `gfx1100` Kernels, Batching, KV-Streaming & CPU Pool (`d03b1f10e`)** — Opt-in `-DSTRATA_HIP_DPP_SHFL=ON` DPP xor shuffles, `STRATA_HIP_MMVQ_IL=1` Wave32 interleaved MMVQ, `STRATA_HIP_RAW_BUFFER_WEIGHTS=1|2` RDNA raw buffer loads, `STRATA_DQ_FAST=1`, `STRATA_MTP_PREFILL_WIDE=1`, `STRATA_KV_SHORT_FAST=1` (+ `#7437` block-slot overflow guard), `STRATA_SLOT_SLIM=1` (borrows primary RoPE and drops unused single-token scratch: `-360.2 MiB` across 5 slots / `-432.3 MiB` across 6 slots), `STRATA_PREFILL_YIELD_TOKENS`, `STRATA_BATCH_ITL_TARGET_MS`, `STRATA_SLOT_READ=1`, `STRATA_POOL_ONE_L3=1`, and `STRATA_POOL_CCD_LOCAL=1` (+ Windows clang-cl AVX-512 CPU flags).
- **Wave D Wave32 HIP Coop GDN/HC, QSA-Sparse MTP, 64-CTA Top-4 & 128K SAM (`6ecc693f5` + audit hardening)** — Zero-`gfx12`-intrinsic ports from `owner/r9700-1213`:
  - `STRATA_MTP_SPARSE_KV=1` (`STRATA_MTP_SPARSE_K`, `STRATA_MTP_LOCAL_WIN`): QSA-sparse `blk.40` MTP attention reusing verified `blk.39` selections with ring-buffer floor safety clamp (`fl >= p_now - window_`), explicit null-selection dense fallback (`floor_cell[1]`), and `cap_` (`ident_`) upper-bound clamp.
  - `mtp_top4_prob` (64-CTA 1-pass online softmax + top-4: **5.32×** at `nv=49152`, **20.63×** at `nv=248320`) and `STRATA_MTP_EARLY_STOP=1` (step-by-step MTP early stopping when `STRATA_SPEC_PROB=1` and `STRATA_SPEC_MIN_P=0.5`: **+16% to +28%** Solo `GEN` decode with 0% batched penalty; also gates `STRATA_MTP_PIPE_MINP`).
  - `STRATA_SUFFIX_SAM=1`: 128K incremental suffix automaton (`SuffixDrafter::SamEngine`, with V3 line-number shadow parity and safe `set_sam_mode(false)` hash-table rebuild) plus pure Wave32 HIP GPU multi-order recency-ring SAM (`r9700_suffix_sam.cu`).
  - `STRATA_GDN_COOP_HIP=1|2` & `STRATA_GR_COOP_HIP=1`: 64-CTA cooperative GDN mixer (Mode 1 0-ULP exact 8-wave, Mode 2 fast 16-wave, with full 16-byte pointer alignment guards) and 64-CTA 0-ULP exact cooperative HC (`q4`-guarded), using hardware co-resident CTA occupancy checks (`mp_cnt * cudaOccupancyMaxActiveBlocksPerMultiprocessor >= 64`) for safe activation on 48-WGP (`96-CU`) RDNA3 GPUs.

## Building on Windows (ROCm / HIP `gfx1100`)

```powershell
cmake -S engine -B build-q4lite-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 `
  -DSTRATA_GEOMETRY=q4_lite

cmake --build build-q4lite-gfx1100 --target strata
```

Unit tests:
```powershell
.\build-q4lite-gfx1100\kv_grow_rules_test.exe
.\build-q4lite-gfx1100\suffix_drafter_test.exe
```

## Recommended RX 7900 XTX Production Configuration (`Qwen4-35B-A3B` IQ3_S, 5-Slot 256K + MTP `1207`)

**Key CLI args:**
`--kv int8 --kv-resident 8192 --ple-io mmap --max-context 262144 --prefill 8192 --vram-reserve-mib 1024 --spec 8 --spec-min-p 0.5 --lookup-max-t 16 --lookup-sizes 10,12,16 --conversation-cache-mib 6144 --conversation-cache-min-free-mib 8192 --ssd-experts --vision`
(using the original `Qwen4-35B-A3B` `IQ3_S` weights with shared `IQ4_NL` PLE table, `"qwen4_mtp": "<path/to/mtp-rt-1207>"`, `"qwen4_mtp_mode": "auto"`, `"qwen4_mtp_spec": 8`, `STRATA_HC_Q8=0` lossless BF16 hyper-connections, `STRATA_HEAD_Q4=0` pure `Q6_K` head, and elastic CPU vision; 5 slots keep post-load free VRAM at `~2.86–2.92 GiB`, safely above the Windows WDDM `~2.8 GiB` cliff).

**Server & sampling settings:**

```json
{
  "parallel": 5,
  "effort": "high",
  "thinking": "on",
  "sampling": {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0
  },
  "tool_name_case": "fold",
  "reasoning_loop_recovery": "wrap",
  "shell_loop_feedback": true,
  "opencode_idle_guard": true
}
```

**Recommended client settings (e.g. OpenCode):**
- **Reasoning caps:** Default (`high`) `8,192` tokens · `low` `2,048` tokens *(recommended for parallel subagents)* · `xhigh` `16,384` tokens · `off` disabled (`32,768` max output tokens)
- **Parallelism:** Check `/props` → `total_slots` (`5`). An external orchestrator can dispatch up to **5 concurrent workers** (`5 → 5`); a local Qwen 4 orchestrator holds 1 slot itself (`5 → 4` workers).
- **Non-thinking (`off`) sampling preset:** `temperature: 0.7`, `top_p: 0.80`, `top_k: 20`, `min_p: 0.0`, `presence_penalty: 1.5` (thinking turns keep the server defaults above: `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0.0`).

**Environment variables (`env`):**

```json
{
  "STRATA_SPILL_STREAM": "1",
  "STRATA_ARENA_RAM_WAIT_S": "0",
  "STRATA_RESIDENT_HEADROOM_GIB": "5",
  "STRATA_QSA_ROWS": "1",
  "STRATA_VERIFY_QDEDUP": "1",
  "STRATA_FUSE_HEAD_GR": "1",
  "STRATA_Q8_INPLACE": "1",
  "STRATA_SERVE_OWN_BUFFERS": "1",
  "STRATA_EXPDEC": "0",
  "STRATA_FUSE_DENSE_MMVQ": "1",
  "STRATA_PF_F16": "2",
  "STRATA_PF_DM16": "1",
  "STRATA_PF_HCDOWN": "2",
  "STRATA_PF_FUSED": "1",
  "STRATA_ATTN_V3": "1",
  "STRATA_SELECT_LONG": "1",
  "STRATA_SELECT_LONG_AT": "16384",
  "STRATA_FUSE_CONVAB": "1",
  "STRATA_SPEC_COST": "1",
  "STRATA_SPEC_MIN_P": "0.5",
  "STRATA_SPEC_PROB": "1",
  "STRATA_SPEC_PROB_GATE": "top",
  "STRATA_SPEC_MAX": "8",
  "STRATA_SPEC_GREEDY_DELTA": "0.0",
  "STRATA_SPEC_COUPLED": "1",
  "STRATA_SPEC_GUMBEL": "1",
  "STRATA_MTP_HIP_PRIO": "1",
  "STRATA_KV_GROW_FLOOR": "10240",
  "STRATA_HIPBLASLT_TUNING": "<path/to/terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt>",
  "STRATA_GDN_CHUNKED": "3",
  "STRATA_GDN_FUSE": "1",
  "STRATA_HIP_WMMA": "1",
  "STRATA_PA_FAST": "1",
  "STRATA_SELECT_WMMA": "1",
  "STRATA_SELECT_F16": "4",
  "STRATA_MMVF_ROWS": "0",
  "STRATA_GDN_AB_HIP": "2",
  "STRATA_GDN_BV8": "2",
  "STRATA_GDN_SPLIT": "8",
  "STRATA_Q6_PACKED": "0",
  "STRATA_HC_Q8": "0",
  "STRATA_GR_DOWN_RPW": "1",
  "STRATA_GR_Q32_G": "1",
  "STRATA_GR_DOWN_HIP": "2",
  "STRATA_GR_UP_HIP": "5",
  "STRATA_ROUTER_HIP": "1",
  "STRATA_ROUTER_FUSE_PLAN": "0",
  "STRATA_EXPERT_GFX11": "3",
  "STRATA_SH9_HIP": "2",
  "STRATA_RDNA_MMVQ_WIDE": "3",
  "STRATA_RDNA_IQ4XS_V2": "2",
  "STRATA_MTP_FUSE_PICK_HIP": "1",
  "STRATA_MTP_SH9": "1",
  "STRATA_MTP_HC_Q8": "0",
  "STRATA_MTP_Q8_PACK": "1",
  "STRATA_MTP_GREEDY_BURST": "1",
  "STRATA_MTP_EARLY_STOP": "1",
  "STRATA_MTP_WINDOW": "2048",
  "STRATA_MTP_PIPE_MINP": "0",
  "STRATA_MULTI_BLOCK_ARGMAX": "1",
  "STRATA_VERIFY_ASYNC_SAMPLE": "1",
  "STRATA_SAMPLER_FAST": "1",
  "STRATA_HEAD_Q4": "0",
  "STRATA_SUFFIX_V2": "1",
  "STRATA_SUFFIX_V3": "1",
  "STRATA_SUFFIX_SHADOW": "1",
  "STRATA_TOPK_WIDE_V2": "2048",
  "STRATA_TOPK_WIDE_V2_DEC": "1",
  "STRATA_TOPK_MULTI": "0",
  "STRATA_NH_V2": "2",
  "STRATA_SCORES_WMMA": "2",
  "STRATA_PF_FUSE_COMBINE_WRITE": "1",
  "STRATA_HC_UPMIX_XN": "1",
  "STRATA_PA_PAIR": "1",
  "STRATA_PF_R_BF16": "1",
  "STRATA_PF_HC_REGION": "1",
  "STRATA_PF_GDN_F16": "1",
  "STRATA_PREFILL_WARM_Q4": "1",
  "STRATA_PF_COMPACT": "1",
  "STRATA_PF_WDDM_YIELD": "20",
  "STRATA_PREFILL_RING": "16",
  "STRATA_SELECT_POOL16": "1",
  "STRATA_DF_PLE": "1",
  "STRATA_PLE_FUSE4": "1",
  "STRATA_EMB_REUSE_ACCOUNT": "1",
  "STRATA_GDN_PAIR_QKVZ": "1",
  "STRATA_ROUTER_TOPK_FAST": "1",
  "STRATA_GDN_OUT_NORM_128": "1",
  "STRATA_VK_DPP": "1",
  "STRATA_PLE_COMPACT": "1",
  "STRATA_PLE_COPY_STREAM": "1",
  "STRATA_BATCH_QSA_STREAM_OPT": "1",
  "STRATA_BATCH_HIP_GROUPS": "1",
  "STRATA_BATCH_SHARE_ROPE": "1",
  "STRATA_BATCH_MTP": "1",
  "STRATA_BATCH_MTP_FUSED": "1",
  "STRATA_BATCH_ASYNC_COMMIT": "1",
  "STRATA_BATCH_MTP_DYNAMIC": "2",
  "STRATA_BATCH_MTP_SFX": "1",
  "STRATA_ROUTER_HIP_WIDE": "1",
  "STRATA_QSA_ATTN_BATCH64": "1",
  "STRATA_ATTN_MERGE_V2": "1",
  "STRATA_ATTN_V3_SLOTS": "1",
  "STRATA_PAIR2_WIDE_HIP": "1",
  "STRATA_RDNA_Q80_PAIR_WIDE": "1",
  "STRATA_GR_WIDE_HIP": "2",
  "STRATA_SLOT_SLIM": "1",
  "STRATA_KV_SHORT_FAST": "1",
  "STRATA_SLOT_READ": "1",
  "STRATA_ARENA_PIN_GIB": "none",
  "STRATA_LM_HIP": "1",
  "STRATA_COALESCE_LCP": "1",
  "STRATA_PREFILL_LM_TOKENS": "16384",
  "STRATA_COALESCE_PREFILL": "5",
  "STRATA_COALESCE_TOKENS": "524288",
  "STRATA_COALESCE_DELTA_BUDGET": "1",
  "STRATA_COALESCE_MIN_REQS": "2",
  "STRATA_COALESCE_BURST_MS": "500",
  "STRATA_COALESCE_WAIT_MS": "150",
  "STRATA_COALESCE_SOLO_WAIT_MS": "100",
  "STRATA_PARALLEL_STICKY_S": "120",
  "STRATA_PARK_SEGPOOL_MIB": "1024",
  "STRATA_PARK_ASYNC": "0",
  "STRATA_KV_HOST_DMA": "1"
}
```

> **Why 5 slots (`parallel: 5`) + `--prefill 8192 --kv-resident 8192 --ple-io mmap` + `STRATA_HC_Q8=0` + `STRATA_HEAD_Q4=0` + `STRATA_SLOT_READ=1` + `STRATA_SPEC_PROB_GATE=top` is the RX 7900 XTX Engine `0.1.99` sweet spot:** Earlier runs with `--prefill 16384 --kv-resident 16384 --ple-io ram` locked `33.7+ GiB` RAM and left only `914–1,211 MiB` free VRAM. Combining **`--prefill 8192`** (`+952 MiB` VRAM, prompt buffers `2.35 → 1.42 GiB`), **`--kv-resident 8192`** (`+500 MiB` VRAM, `73.0%` VRAM hit rate at 64K), **`--ple-io mmap`** (`-10.2 GiB` working-set RAM, `-12.4 s` cold boot, vs `-30.3%` B5 loss with `direct`), and **`--conversation-cache-mib 6144` / `STRATA_PARK_SEGPOOL_MIB=1024`** (`STRATA_SPILL_STREAM=1`) frees enough VRAM for **100% lossless BF16 hyper-connections (`STRATA_HC_Q8=0`) + Pure `Q6_K` LM Head (`STRATA_HEAD_Q4=0`) + `10,240/10,240` resident experts + HIP Zero-Loan Tail Arena**. On Engine `0.1.99` (`v0.2.47`), **`parallel: 5`** keeps post-load free VRAM at **`2,863–2,921 MiB`** — cleanly above the Windows WDDM `~2.8 GiB` local-VRAM cliff — delivering **`4,226.0 tok/s` `B=5` Shared-14K PP (`3.04×` vs `0.1.96`)**, **`1,454.3 tok/s` Diverse-3.5K PP (`+14.1%`)**, **`328.6 tok/s` `B=5` Decode (`p50=69.4`, `min=66.3`)**, and `5.4–5.7 s` co-reads with `0` `layer-major` declines. (`parallel: 6` on `0.1.99` drops free VRAM to `~2,278 MiB`, below the `2.8 GiB` WDDM cliff, where single-super-chunk `layer-major` co-reads stall; use `parallel: 6` only on `0.1.96` or with `STRATA_HEAD_Q4=1` if you need `+125 MiB` VRAM.)

## Benchmarks (RX 7900 XTX · Qwen4-35B-A3B IQ3_S · 256K INT8 KV)

Measured on an **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM, stock 360W PPT, Windows / TheRock ROCm 10.2 / Clang 24)** running `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`10,240/10,240` experts VRAM-resident) with MTP `1207`.

### 1. Lossless Long-Context Scaling (`16K → 250K`, Pure `Q6_K` Head, `PF_COMPACT=1`, 0 Evictions)

| Context | Prior Evicting (`1,476` evicted) | Pure `Q6_K` Head (`HEAD_Q4=0`) | Opt-In `Q4_0` Head (`HEAD_Q4=1`) | Prefill (`Q6_K`, stock 360W) | Residency / Notes |
|---|---:|---:|---:|---:|---|
| **16K** | — | **250.4 tok/s** | 244.8 tok/s | **8,625 tok/s** | `10,240/10,240` resident |
| **64K** | — | **259.7 tok/s** | 273.5 tok/s | **8,306 tok/s** | `10,240/10,240` resident |
| **181K** | 145.0 tok/s *(7,830 pp)* | **212.7–228.7 tok/s** *(+47% to +58%)* | 219.5 tok/s | **8,097 tok/s** | Zero-doorbell graph restored |
| **250K** | OOM / evicts | **274.3 tok/s** | 288.5 tok/s | **7,838 tok/s** | `0` evictions · 250K needle PASS |

### 2. 160K Live Coding-Agent Session (`T=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`) & PR `#8894` 0-ULP Verification

3-turn 160K OpenCode conversation with mid-session park/restore (`2,048` generated tokens across 160K turns):

| Drafter / Configuration | 160K 3-Turn Weighted Mean | T1 (160K fresh) | T3 (160K restore) | T4 (161K, 1024 tok) | Verdict |
|---|---:|---:|---:|---:|---|
| **MTP `1207` + `SUFFIX_V3` + `PLE_FUSE4` (deployed)** | **239.3 tok/s** | 234.8 tok/s | **256.1 tok/s** | 233.9 tok/s (`10.55 ms/r`) | **Winner** |
| DFlash-2 `q8body-selbf16` (`spec=8`, `conf=0.35`, fixed ring) | 225.7 tok/s | 205.5 tok/s | 211.9 tok/s | 245.9 tok/s (`10.65 ms/r`) | Slower on `T=1.0, pen=1.5` |
| MTP `1207` + `STRATA_MTP_DROP_TAIL=1` | 225.3 tok/s | 234.4 tok/s | 221.5 tok/s | 222.9 tok/s (`10.18 ms/r`) | Drops `tok/r` (`2.47 → 2.27`) |
| DFlash-2 `q8body-selbf16` (`conf=0.10 / 0.0`) | 208.4 / 174.7 tok/s | 206.1 / 180.9 | 216.4 / 175.1 | 205.7 / 171.5 | Over-offers at `T=1.0` |

Paired PR `#8894` 0-ULP kernel verification (`STRATA_GDN_PAIR_QKVZ=1`, `STRATA_ROUTER_TOPK_FAST=1`, `STRATA_GDN_OUT_NORM_128=1`, `STRATA_VK_DPP=1` vs `187b4be46` baseline):

| Workload | Baseline `verify_ms` | PR `#8894` 0-ULP `verify_ms` | Delta | Decode `tok/s` | Deterministic Parity |
|---|---:|---:|---:|---:|:---:|
| **Short Fixed `T=4`** *(2× interleaved)* | 7.730 ms | **7.710 ms** | **-0.020 ms** | 295.2 → **295.8** | **256/256 EXACT** |
| **64K Fixed `T=4`** *(2× interleaved)* | 8.395 ms | **8.365 ms** | **-0.030 ms** | 255.1 → **255.9** | **256/256 EXACT** |
| **160K OpenCode `T1`** *(`T=1.0, pen=1.5`)* | 8.85 ms *(avg T 3.68)* | **8.78 ms** *(avg T 3.77)* | **-0.070 ms** | 230.4 → **241.6** | `T=1.0` sampled |
| **160K Prefill** *(160,322 tok)* | 18.72 s | **18.71 s** | -0.01 s | 8,562 → **8,571 pp** | 0 regression |

### 3. KV Cache Quantization Sweep (`pf=16384`, `PF_COMPACT=1`)

Only `int8` activates RDNA3 WMMA fused-gated prefill attention on `gfx1100`:

| KV Format | 181K Prefill | All-5 Weighted Decode | 256K KV Footprint | Verdict |
|---|---:|---:|---:|---|
| **`int8` (deployed)** | **8,458 tok/s** | **277.4 tok/s** | `2.84 GiB` | **Best speed + lossless fit** |
| `q4_0` | 5,740 tok/s *(-32%)* | 253.9 tok/s | `~1.6 GiB` | Loses WMMA prefill path |
| `k8v4` | 2,251 tok/s *(-73%)* | 230.3 tok/s | `~2.2 GiB` | Scalar fallback |
| `fp16` | OOM | N/A | `~5.6 GiB` | Exceeds 24 GiB VRAM |

### 4. Rigorous Quality Scorecard (Pure `Q6_K` Head vs Prior `Q4_0` Head Baseline)

| Evaluation Suite | Prior Baseline (`Q4_0` Head) | Lossless Pure `Q6_K` Head | Delta / Notes |
|---|---:|---:|---|
| **OpenAI HumanEval** *(164 items, deterministic)* | 146 / 164 (89.0%) | **151 / 164 (92.1%)** | **+3.05 pp** *(+5 / -0)* |
| **OpenAI GSM8K** *(100 items, deterministic)* | 98 / 100 (98.0%) | **96 / 100 (96.0%)** | -2.00 pp |
| **AllenAI ARC-Challenge** *(100 items)* | 92 / 100 (92.0%) | **93 / 100 (93.0%)** | **+1.00 pp** |
| **GSM8K-Think (20) + Long Needles (2)** | 20 / 22 | **20 / 22** | 0.00 pp |
| **386-Item Overall** | 356 / 386 (92.23%) | **360 / 386 (93.26%)** | **+1.04 pp** *(231.0s vs 237.7s)* |
| **210-Trial `T=0.7` (3 seeds)** | 193 / 210 (91.90%) | **195 / 210 (92.86%)** | **262.8 tok/s · 0/60 loops** |
| **Vision OCR + Strict JSON + 250K Needle** | 7 / 7 | **7 / 7 + 250K Needle** | **PASS** |
| **Tier-1 Qwen4 Serve Reliability Suite** | — | **105 / 105** | 0 failures (tool/think/rescue) |

### 5. Multi-Slot Batch Scaling (`B4 / B5 / B6 / B8`), Headroom A/B & Live T3 Swarm Verification

Measured on RX 7900 XTX (`gfx1100`, 24 GiB VRAM, Windows 11, HIP `q4_lite`, `Qwen4-35B-A3B` `IQ3_S` + Pure `Q6_K` head, `--kv int8`, MTP `1207`, `STRATA_SPEC_COST=1`, `STRATA_SPEC_PROB_GATE=top`):

**Combined Headroom & Batch Scaling (`--prefill 8192 --kv-resident 8192 --ple-io mmap` vs prior `pf16K/kvr16K/ram` baseline):**

| Concurrency / Arm | Boot | Free VRAM | RAM WS | Solo / `B1 64K` (pp / dec) | Full-Batch Short (agg / slot) | `N×16K LCP` `BCO` (pp / dec agg) | `N×16K T2` (`slot_read`) & Buffers |
|---|---:|---:|---:|---:|---:|---:|---|
| **`--batch 4`** *(prior `pf16K/kvr16K/ram`)* | — | `~2,250 MiB` | — | `B1 16K`: `8,434`/`226.6` | `485.8` (`138.0/s`) | `4×4K` LCP: `10,590`/`494.6` | Own buffers (`no loan`) |
| **`--batch 5`** *(prior `pf16K/kvr16K/ram`)* | `28.2 s` | `1,211 MiB` | `33.7 GiB` | `259.7` · `8,926`/`217.2` | `551.7` (`124.4/s`) | `28,745` (`4/4`) / `547.6` (`101/s`) | Own (`2.35G`), `2.15 s` (`sr=5`) |
| **`--batch 5`** *(`pf8K + kvr8K + mmap`)* | `15.0 s` | **`2,660 MiB`** | **`23.5 GiB`** | `260.1` · `8,704`/`220.8` | `554.2` (`122.1/s`) | `27,851` (`4/4`) / `556.2` (**`101/s`**) | Own (`1.42G`), `2.22 s` (`sr=5`) |
| **`--batch 6` (recommended)** *(`pf8K + kvr8K + mmap`)* | **`14.5 s`** | **`2,156 MiB`** | **`26.4 GiB`** | **`268.5`** · `8,725`/`223.2` | **`605.6`** (`107.2/s`) | **`31,001`** (**`5/5`**) / **`592.4`** (`90/s`) | **Own (`1.42G`), `2.51 s` (`sr=6`)** |
| **`--batch 8`** *(`pf8K + kvr8K + mmap`)* | `16.6 s` | `1,148 MiB` | `33.3 GiB` | `275.0` · `8,695`/`221.0` | **`659.3`** (`84.9/s`) | `30,674` (`0/7`, `decl=1`) / `629.8` (`53/s`) | **Own (`1.42G`, no loan!)**, `3.12 s` (`sr=8`) |

- **10-Arm Single-Knob Headroom A/B Summary (`--batch 5`):**
  - `--ple-io mmap` vs `ram`: **`-10.2 GiB` working-set RAM**, **`-12.4 s` boot** (`26.5 → 14.1 s`), **`+2.5%`** on `5×16K` decode; by contrast `--ple-io direct` dropped `5×16K` decode by **`-30.3%`** (`531.4 → 370.6 tok/s`).
  - `--prefill 8192` vs `16384`: **`+952 MiB` free VRAM** (`1,274 → 2,226 MiB`), **`+6.2%`** faster `5×16K` decode, only `-1.9%` at 16.5K / `-5.2%` at 32K solo prefill (`pf8K` also beat `pf12K` by `+10–12%` on batched 16K decode).
  - `--kv-resident 8192` vs `16384`: **`+500 MiB` free VRAM**, **`73.0%`** VRAM hit rate at 64K (`78.9%` at 32K), **`+5.4%`** faster `5×16K LCP` prefill, zero quality loss.
  - `STRATA_CPU_HEAD_ROWS` + `STRATA_CPU_HEAD_FREE_VRAM=1`: `32K` rows (L3-resident) freed `+55 MiB` at `-6.0%` solo / `+4.5%` B5; `65K`/`124K` spilled past L3 into DDR5 and cut solo decode `-22%` to `-51%` — kept off in production.
- **Live Batch-6 Production HTTP Verification (`pf8K + kvr8K + mmap`, `T=0.6`, Vision + Loop Guards active):** `10,240/10,240` experts resident, `CUDA0 keeps its own prompt buffers (1.42 GiB of 3.77 GiB free): no loan`, **`2,113 MiB` VRAM free**, **`24.09 GiB` working-set RAM** (`10 s` ready), exact `top gate` active; Solo `T=0.6` **173.4 tok/s** e2e (`160` tok in `0.92 s`); 6-way shared-system burst coalesced all 6 prompts in **`242 ms`** (`2,055 MiB` free before; **`450.0 rows/s`** wall-clock, **`99.9%` decode duty**, `333.4 agg e2e tok/s`); 6-way follow-up ran 6/6 turns in-slot via `STRATA_SLOT_READ=1` (`0.0 ms` setup, **`98.1%` decode duty**, `311.4 agg e2e tok/s`).

**Live T3 Code Multi-Agent Swarm Comparison (`Qwen4-35B-A3B` IQ3_S, `T=0.6`, real OpenCode multi-turn codebase audits):**

| Live Swarm Metric | Prior `--batch 6` (`pf16K/kvr16K/ram`, `914 MiB` free, `SLOT_READ=0`) | Prior `--batch 5` (`pf16K/kvr16K/ram`, `1,239 MiB` free, `SLOT_READ=1`) | **New `--batch 6` Headroom** (`pf8K/kvr8K/mmap`, `LM_TOKENS=16384`, `2,109 MiB` free, `SLOT_READ=1`) |
|---|---:|---:|---:|
| **Agents completed cleanly** | 5 / 6 *(1 interrupted on `grep` loop)* | **5 / 5** *(0 loops, 0 cancels)* | **6 / 6** *(0 loops, 0 cancels, `178.5K` max ctx)* |
| **Window latency (`ms/window`)** | `17.91 ms` (`460.6` pure r/s) | `15.38 ms` (`432.6` pure r/s) | **`13.73 ms`** (`-23.3%` ITL; main 6-slot burst `439.5` pure / `311.9` wall r/s) |
| **Batch decode duty cycle** | `68.5%` *(31.5% paused)* | `74.2%` *(25.8% paused)* | **`78.0%`** *(only `22.0%` paused; tail bursts `99.7%–100.0%`)* |
| **`BCO` coalesced prefills** | `0 / 7` *(all 7 declined)* | `4 / 7` | **`3 / 3` (`100%`, `0` declines!)** — `33.1K` burst in `3.87 s` (**`8,547 tok/s`**), `24.9K` in `2.89 s` (**`8,634 tok/s`**) |
| **VRAM free before `BCO` super-chunks** | `914 MiB` *(declined)* | `1,128–1,134 MiB` | **`2,022–2,032 MiB`** *(rock-solid; `0` DXGI collapse)* |
| **`STRATA_SLOT_READ=1` in-slot turns** | `0` | `26` turns (`0.30 ms` setup) | **`25` turns** (**`0.20 ms`** median setup) |
| **Small `<500` tok non-BCO serial prefill** | `133` turns (`43.6 s`) | `33` turns (`12.1 s`) | `40` turns (**`14.7 s`**, `-66%` vs prior B6) |
| **Batch MTP acceptance** | `80.3%` (`92,918 / 115,672`) | `89.6%` (`60,545 / 67,555`) | **`98.1%`** (`54,844 / 55,911`, exact `top` gate) |
| **Per-turn HTTP decode (`tok/s`)** | — | med `88.0` · mean `95.2` · max `214.1` | **med `91.5` · mean `114.1` · min `28.0` · max `239.8`** (`150` turns, `119,307` tok) |
| **KV `OVERFLOW` warnings / Post-swarm RAM** | `51` / `~11.9 GiB` free | **`0`** / `~11.9 GiB` free | `12` *(masked safely at `178.5K`)* / **`14.41 GiB` free** |

*Why `STRATA_PREFILL_LM_TOKENS=16384` matters on Windows WDDM: an earlier New Batch-6 swarm run with `STRATA_PREFILL_LM_TOKENS=80000` allowed a single `37,716`-token (`~1.05 GiB`) super-chunk that spilled in WDDM (`23.1 s` at `1,633 tok/s`) and shrank DXGI headroom to `256 MiB` (`5/7` `BCO`, `67.0%` duty, `74.0` median HTTP tok/s). Capping `STRATA_PREFILL_LM_TOKENS=16384` (`<= ~460 MiB`/super-chunk) eliminated the spill completely (`8,547–8,634 tok/s`, `3/3` `BCO`, `2,022–2,032 MiB` steady free VRAM, `78.0%` duty, `91.5` median / `114.1` mean HTTP tok/s).*

- **Wave D Opt-In Highlights (`6ecc693f5` + audit hardening on RX 7900 XTX):**
  - `STRATA_MTP_EARLY_STOP=1` (`STRATA_SPEC_PROB=1`, `STRATA_SPEC_MIN_P=0.5`): Solo `GEN` decode **204.6 → 262.6 tok/s** short (**+28.3%** at B5; **+17.2%** at B6), **222.4 → 261.9 tok/s** at 8K (**+17.8%** at B5; **+23.6%** at B6), **186.8 → 216.2 tok/s** at 32K (**+15.7%**), with 0% regression on `BGEN-1`/`BGEN-5`/`BGEN-6`.
  - `mtp_top4_parity.exe`: 64-CTA 1-pass online softmax + top-4 **46.59 → 8.75 µs (5.32×)** at `nv=49152` and **234.45 → 11.37 µs (20.63×)** at `nv=248320`.
  - `r9700_suffix_sam_test.exe`: 0 failures across 4×128K streams (CPU SAM query `0.04–0.08 µs`, GPU Wave32 SAM 128K build `0.098–0.165 ms`, root query `7.50–13.35 µs`, inc8 ingest `5.68–7.00 µs`).
  - `STRATA_GDN_COOP_HIP=1` (240 resident CTAs on 48 WGPs): **0-ULP bit-exact** vs exact FP32 GDN ref (`256/256` P1, `64/64` P2A), **+2.8% P1 / +2.5% P2A** vs exact ref (kept opt-in; `GDN_BV8=2` remains faster on short prompts).
  - `STRATA_GR_COOP_HIP=1` (144 resident CTAs on 48 WGPs): **0-ULP bit-exact** vs exact FP32 HC ref (`170/170` P1, `64/64` P2A), **+4.2% P1 / +2.8% P2A** vs exact ref (kept opt-in; `GR_WIDE_HIP=2` remains faster on short prompts).

### 6. Historical Wave 1–7 Progression & Cross-Engine Reference

| Metric (`0.1.76` Baseline → Wave 7) | `0.1.76` Baseline | Wave 7 (`Q6_K`) | Wave 7 (`Q4_0`) | Gain |
|---|---:|---:|---:|---:|
| **Prefill 16K / 62K** | 5,555 / 5,342 tok/s | 7,078 / 6,736 tok/s | 7,275 / 6,988 tok/s | **+31%** *(now 8,625 / 8,306 in Waves 8–12)* |
| **Code Greedy (`temp=0`, 400 tok)** | 266.9 tok/s | 312.4 tok/s | 335.1 tok/s | **+25.6%** |
| **44K Agent File Rewrite (`temp=0`)** | — | 421.1 tok/s | 472.2 tok/s | `99.0%` suffix acc |
| **Profiled Verify GPU (`T=1 / T=4 / T=8`)** | 8.99 / 9.77 / 13.44 ms | 6.85 / 8.68 / 11.09 ms | 6.62 / 8.45 / 10.86 ms | **-26% / -14% / -19%** |

| Engine (Prior `0.1.75.2` Apples-to-Apples Greedy Suite, 400 tok) | Prose | Code | Arith | Mean Decode | Cold Prefill (~12–13K) |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` ROCm (no spec) | 95.8 | 96.5 | — | 96.2 t/s | — |
| `llama.cpp` ROCm (`DFlash-2 n=3`) | 96.2 | 135.1 | 185.4 | 138.9 t/s | 3,028 t/s |
| `llama.cpp` Vulkan (`DFlash-2 n=3`, Q8 256K) | 106.8 | 146.5 | 201.6 | 151.6 t/s | 2,603 t/s |
| Stock Strata (`0.1.75.2` IQ3_S baseline) | 159.3 | 186.5 | 191.7 | 179.2 t/s | 2,560 t/s |
| **Strata-7900XTX (`0.1.75.2` DFlash-2)** | **171.4** | **246.9** | **369.1** | **262.4 t/s** | **6,109 t/s** |

## Mistral 5 NemoChonk-Nano-95B-A7B MXFP4 (`strata-nemochonk`, Phase 13–14)

Dedicated zero-GGML HIP + AVX-512 engine (`engine/src/nemochonk/`, commits through `d0552558a`) tuned for hybrid 24 GiB VRAM + 64 GiB DDR5 (`~64 GB/s` practical / `92.8 GB/s` DDR5-5800 dual-channel theoretical peak) on RX 7900 XTX + Ryzen 9 9900X:

### Phase 9–14 Engineering Highlights (Phase 9–13 Default-ON, Phase 14 Strictly Opt-In)
- **Logical VRAM Arena & 4K-Paged DSA KV (Phase 9B.4 / 11 / 12A):** Dynamic 4K-paged Q8_0 KV + Q8_0 indexer cache sharing VRAM with the resident expert cache (~4,558–4,630 / 14,848 experts resident, ~31%), bounded 4K MTP KV ring (`MTP_ARENA_MAX=64`), deferred arena refill, and in-place multi-slot prefix rewind.
- **Single-Submission GPU<->CPU Decode Mailbox & Dedicated 10+1+1 Pinning (Phase 9B.2 / 12B / `2aaba159c`):** Lock-free coherent 64B-aligned GPU<->CPU cold-expert handoff with 10 physical Zen 5 decode workers + 1 dedicated GPU/HTTP host core + 1 OS spare core, pinned `h_argmax_id`, and compute-queue row scatter.
- **Hybrid Split-64 Column-Major MXFP4 W2 (Phase 13A):** ReLU² produces ~84% exact-zero activations; CPU column-major zero-skip cuts `pool_compute` by **`-40.8%`**, paired with 3.5 µs GPU repack + row-major `unsafeAtomicAdd`.
- **Native RDNA3 WMMA Chunked WY GDP Prefill, Dynamic `IDX_TILE` & 4×8 PCIe Staging Ring (Phase 10B / 10C / 13B / 13C):** Wave32 WMMA Chunked WY GDP prefill (**`1.93×`** kernel speedup, `1.678 -> 0.871 ms`), dynamic `IDX_TILE` (**`-34.9%`** `DsaIdxAttn` at PP16K, `688.8 -> 448.1 ms`), calibrated CPU/PCIe cold-expert prefill split + 4×8 staging ring (**`-76.6%`** `exposed_wait`, `1,705 -> 399.4 ms`), RDNA3 WMMA MQA decode, and 256-CTA F32 router GEMV.
- **Windows Direct-IO GGUF Loader (`FILE_FLAG_NO_BUFFERING`, Phase 13C):** 4 MiB sector-aligned bounce reader bypasses the Windows Standby File Cache, cutting 52+ GB cold model load from **`66–82 s` -> `28.5 s`** (**`-60.9%`**) with zero pagefile eviction.
- **Dynamic Any-Slot Solo MTP Handoff, Auto Decode Promo Cap (1/4) & Opt-In Confidence Early-Stop (Phase 11 / 13D):** Any active slot automatically switches to Solo MTP (`d=3` + lookup `3`) when concurrent streams drop to 1; automatic `step_promo_cap` (`1` solo, `4` batched `B>=2`) warms VRAM hit rate `63.4% -> 70.4%` in 128 steps (**`+19.5%`** on `B=4 32K`); opt-in `STRATA_NC_MTP_CONF_STOP=0.70` (`nc_argmax_conf_f32`) lifts greedy solo peak to `122.5 tok/s` (`-O` default OFF).
- **Track A/B/C `0.1.99` Upgrades (`6ac61a752..65d62b1f1`):** Wired Strata's line-number-stripped **`ShadowCodec`** into NemoChonk's suffix drafter (**`+34.1%`** on code rewrites: `112.2 → 150.4 tok/s`, peak `157.4`), linked adapter-wide **`nc_win_hip_wddm.cpp`** (`D3DKMTQueryStatistics` + `3,584 MiB` safety margin preventing `286 tok/s` WDDM paging collapse → `~3,000 tok/s`), added **`STRATA_NC_COPY_STREAM_PRIO=1`** + `GPU_MAX_HW_QUEUES=8` (`+6.1%` solo prose `T=0.7`), enabled Zen 5 AVX-512 VNNI + DPP shuffle build flags, and ported PR **`#12485`** Wave32 `permlane16` DPP shuffles into the `ncx` HIP runtime (`ncx_hip_dpp_test` `0/4096` max, `0/131072` FWHT, `6/6` zero-spill).
- **Opt-In Zero-Copy Pinned Host Expert DMA & Expanded `STRATA_NC_DECODE_PROMO_CAP=1..28` (Phase 14, `d0552558a`):** Single-file change in `engine/src/nemochonk/nc_engine.cu` (`+200/-21`, zero GPU kernel changes). Aligns host expert arenas to 4 KiB (`NcAlignedHostBuf`) and, when **`STRATA_NC_PIN_EXPERTS=1`** (default `0`, honoring the ROCm/HIP multi-GiB `hipHostRegister` caveat), registers trunk MoE layers via `cudaHostRegister` up to **`STRATA_NC_PIN_EXPERTS_GIB`** (auto cap `min(62% RAM, RAM - 18 GiB)` = `39.31 GiB` on 64 GiB Windows 11, `75%` on Linux; fails closed when budget is `0`), pinning **24/29 MoE layers (`38.25 GiB`)** on 64 GiB Windows (`mtp.moe` layer 29 stays unpinned) and cleanly unpinning in `NcEngine::unload()` before arena free (`2.63–3.23 s` verified across 2 full reload cycles with `0` warnings). Skips the 3.15 MiB synchronous `std::memcpy` bounce copy at `finish_decode_mailbox_step`, `finish_moe_routed` (retaining the 8-slot `promo_ring_ev` throttle for `T >= 32` prefill), `arena_step_refill`, and `arena_warm_from_prompt`, and raises `STRATA_NC_DECODE_PROMO_CAP` clamp from `1..8` to `1..28` (unset defaults unchanged: `1` solo / `4` batched).

### Building `strata-nemochonk` on Windows (TheRock ROCm 10.2 / HIP 7.17 / `gfx1100`)

```powershell
cmake -S engine/src/nemochonk -B build-nemochonk-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DNEMOCHONK_HIP=ON `
  -DSTRATA_BUILD_TESTS=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build-nemochonk-gfx1100 --target strata-nemochonk nc_unit_test
```

### Recommended RX 7900 XTX Production Config (`strata-nemochonk` Phase 13–14)

All Phase 9B–13 optimizations are **default-ON** in the binary; Phase 14 zero-copy pinned host expert DMA is **opt-in** (`STRATA_NC_PIN_EXPERTS=1`, set automatically by `D:\llm\nemochonk-server.ps1` and `D:\llm\nemochonk-scheduled.ps1`). Launch at **High** process priority with `GPU_MAX_HW_QUEUES=8`:

**Batch-4 Hybrid Solo-MTP + Continuous Batching (`--parallel 4`, port `8092`, env: `GPU_MAX_HW_QUEUES=8`, `STRATA_NC_PIN_EXPERTS=1`):**
```powershell
strata-nemochonk.exe `
  --model <path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf> `
  --mmproj <path/to/mmproj-BF16.gguf> `
  --expert-profile <path/to/nemochonk-nano-95b-v2.eprof> --freeze-eprof `
  --served-model-name nemochonk-nano-95b --host 127.0.0.1 --port 8092 `
  --ctx 524288 --parallel 4 --kv q8_0 --idx-kv q8_0 --chunk 8192 --promote 3 `
  --mtp 1 --mtp-depth 3 --mtp-adaptive 1 --mtp-sample 1 --lookup 3 `
  --reasoning low --temp 0.7 --top-p 0.95 --min-p 0.005
```

**Solo MTP 512K (`--parallel 1`, maximum single-stream decode speed):** set `GPU_MAX_HW_QUEUES=8`, `STRATA_NC_PIN_EXPERTS=1`, `STRATA_NC_DECODE_PROMO_CAP=28`, `STRATA_NC_MTP_ARENA_MAX=256`, `STRATA_NC_DRAFT_VOCAB=0` (leave `STRATA_NC_PREFILL_WARM` unset in live serving to avoid `PP2048` prefill warm-up tax) and pass `--parallel 1 --promote 1 --mtp-depth 4`.

### Verified Phase 13–14 Benchmarks (RX 7900 XTX 24 GB + Ryzen 9 9900X DDR5-5800, `Q8_0` KV & Indexer, 512K Ctx)

| Benchmark / Workload | Pre-12 / Phase 10 | Phase 13 Default | Phase 13 Opt-In / Notes |
|---|---:|---:|---|
| **Batch-4 Decode (`B=4 @ 32K`, 512 gen tok)** | `151.4 tok/s` *(Pre-12)* | **`199.5 tok/s`** (`49.9/str`) | `+31.8%` vs Pre-12 · `70.4%` VRAM hit (auto promo cap=4) |
| **Batch-4 Decode (`B=4 @ 4K`, 512 gen tok)** | `151.4 tok/s` *(Pre-12)* | **`179.2 tok/s`** (`44.8/str`) | `+18.4%` vs Pre-12 |
| **Solo MTP Decode Sampled (`t=0.7`, 2K / 4K / 16K)** | `— / 95.5 / 84.8` *(P10)* | **`117.0 / 99.1 / 95.7 tok/s`** | `103.9` mean · **`+12.9%` vs P10 @ 16K** |
| **Solo MTP Decode Greedy (1K / 2K / 4K / 16K / 32K)** | — | **`99.1 / 103.6 / 92.7 / 92.1 / 97.3`** (`97.0` mean) | Opt-in `CONF_STOP=0.70`: **`122.5`** @ 2K, **`100.0`** @ 32K (`101.6` mean) |
| **Solo Prefill Scaling (2K / 4K / 16K / 32K)** | `2,012 / 2,699 / 2,965 / —` *(P10)* | **`1,766 / 2,609 / 3,141 / 3,251 tok/s`** | Peak **`3,191`** @ 16K / **`3,286`** @ 32K (`B=4 32K`: **`3,128`**; matches Pyroclast 16K `3,155` on same PC) |
| **Cold Model Load (52+ GB GGUF, Windows 11)** | `66–82 s` *(paged)* | **`28.5 s`** | **`-60.9%`** via Direct-IO (`FILE_FLAG_NO_BUFFERING`) |
| **Live 4-Subagent OpenCode E2E (116 SSE Turns, 0 Errors)** | — | **`159.6 agg`** B=4 full-run (**`183.8`** `<80K`), **`139.8`** B=3, **`113.6`** B=2, **`84.4`** B=1 MTP | Reached **`410K`** single-slot / **`>1.1M`** combined live KV (`91.0 tok/s` solo MTP @ `405K`, `1,709 tok/s` mean / `828K` tok GPU prefill); `45/45` `nc_unit_test` + `VERIFY-BATCH-SPEC` PASS |

#### Phase 14 Interleaved `A1-B1-B2-A2` ABBA & Parity Verification (`e9426bd32 → d0552558a`)

*Measured on the identical Windows 11 WDDM workstation state (`~3.35 GiB` desktop VRAM occupied → `4,185/14,848` solo / `4,145/14,848` `B=4` resident experts) with exclusive GPU access; independently audited and signed off (`PASS — SIGNED OFF`, Opus 5.6 `max`):*

| Phase 14 Interleaved ABBA Suite (`e9426bd32` vs `d0552558a`) | Decode `tg` All Mean (`min–max`, `n`) | Decode `tg` Warm Mean | Prefill `pp` Warm Mean | VRAM Hit% / Notes |
|---|---:|---:|---:|---|
| **Solo MTP Turbo (`PIN=1, CAP=28, MTP_ARENA=256, DRAFT_VOCAB=0, PREFILL_WARM=256, --promote 1 --mtp-depth 4`)** | `97.87` → **`106.51 tok/s`** (**`+8.83%`**, `p<0.001`, `n=8`) | `98.00` → **`106.73`** (**`+8.91%`**, zero overlap) | `2,230.96` → `2,039.81` (`-8.57%`*, `PREFILL_WARM`) | `61.6% → 71.4%` (`104.02–111.24`) |
| **Pure C++ Isolation (`PIN=1, CAP=28` on top of identical tuned flags, `cbacc94ac`)** | `100.03` → **`105.37 tok/s`** (**`+5.34%`**, `p=0.03`, `n=8`) | `101.20` → **`106.88`** (**`+5.61%`**, `p=0.047`, `n=6`) | `2,083.41` → `2,030.34` (`-2.55%`, `p=0.16`) | `65.4% → 70.6%`; pooled 2-session warm **`+4.65%`** (`p≈0.01`, `n=12`) |
| **Batch-4 Pure `PIN=1` Isolation (`B=4, --promote 3`, identical flags)** | `184.66` → **`192.24 tok/s`** (`+4.10%`, `p=0.19`, `n=6`) | `188.19` → **`198.84`** (**`+5.66%`**, `p=0.01`, peak **`202.35`**) | `2,253.69` → `2,230.82` (`-1.01%`) | `71.8% → 72.7%` (zero `PREFILL_WARM` tax) |
| **Long Prefill Pure `PIN=1` Isolation (`PP12288/TG32`, `--promote 0`)** | `81.88` → `82.34` (`+0.56%`, `n=4`) | `83.25` → `83.00` (`-0.30%`) | `3,100.32` → **`3,125.88`** (`+0.82%`) | `64.5% → 65.1%` |
| **Default-Path Check (`PIN=0`, stock flags)** | `97.62` → `97.95` (`+0.34%`, `n=8`) | `98.16` → `98.17` (`+0.01%`) | `2,227.91` → `2,297.20` (`+3.11%`; cold `n=2/arm` `-10.3%`, unexplained) | `61.4% → 61.2%`; default path stays `PIN=0` |
| **Verification Gates (`d0552558a` / `cbacc94ac`)** | **`54/54`** `nc_unit_test` (`0` fail, `3` skip) | **`64/64`** top-1 across **8** `64×262K` FP32 KLD pairs (`0` non-finite, within `~2–3e-6` base noise) | 2-cycle `PIN=1` reload (`24/29` pinned/unpinned, `16/16` match, `0` warnings) + fail-closed `GIB=0` | Cleanroom Trio **`PASS`** (`0` GGML / `0` MMQ) |

*\*In live serving (`nemochonk-server.ps1` / `nemochonk-scheduled.ps1`), `STRATA_NC_PREFILL_WARM` is left unset so solo prefill avoids the ~`49–80 ms` `PP2048` warm-up tax; single-shot HTTP E2E without `PREFILL_WARM` (`n=1/prompt`, `--ctx 32768`) reached `83.3%` VRAM hit rate (`+8.74%` prose `T=0.7`, `+17.04%` code rewrite, `+4.10%` 3-prompt mean). Live promoted `:8092` Task Scheduler smoke (`524K ctx`, `24/29` layers pinned = `38.25 GiB`): `solo-mtp` delivered **`107.63 tok/s`** cold (`hit=63.4%`) → **`128.00 tok/s`** warm (`hit=82.8%`); `batch4` completed a 4-way concurrent burst at **`189.3 agg tok/s`** (`47.3/slot`, `hit=69.8%–70.4%`).*

---

## Meta Muse-Glimmer 1.5 30B (`strata-glimmer`, `v0.2.47` / `0.1.99` + `gfx1100` Phases G1–G4 + Sprints A–H + Waves 1–2 + Tile-Repack & 0-ULP Prefill)

Native zero-rocBLAS Wave32 WMMA + Batched/Stochastic DFlash-2 + GPU Vision engine (`engine/src/glimmer/`), running **100% VRAM-resident** on RX 7900 XTX (`24 GiB` GDDR6, `960 GB/s` theoretical bandwidth) up to **512K context** with zero WDDM spill and verified 4-arch build (`gfx1031;gfx1100;gfx1151;gfx1201`). See **[docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md](docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md)** for the cross-engine engineering transfer analysis.

### `gfx1100` HIP Enhancements Over Upstream
- **Windows RDNA3 Prefill Stack (`GLIMMER_WDDM_CHUNK_CAP=2048`, `GLIMMER_PREFILL_CHUNK=2048`, `GLIMMER_BATCH_PREFILL_CHUNK=2048`, `GLIMMER_PREFILL_FA_PRETILED=1`, `GLIMMER_PREFILL_FA_V2=1`, `GLIMMER_PREFILL_FUSE_SWIGLU=1`, `GLIMMER_LAST_LAYER_FAST=1`, `GLIMMER_GPU_EMBED_PREFILL=1`, `GLIMMER_WDDM_T1/C1/T2/C2`):** Pre-tiled zero-KV-LDS RDNA3 WMMA FlashAttention (0-ULP on Global + non-wrap SWA), FA2 v2 fallback, fused `SwiGLU -> BF16` dense 128×128 epilogue, opt-in `Q2_K`/`Q3_K` fused prefill (`GLIMMER_PREFILL_FUSED_Q23=1`), Layer-52 `T=1` fast path, exact-FP64 GPU prefill embedding, env-overridable WDDM chunk tiers (`GLIMMER_WDDM_C1=1536` at 64K–192K), and startup code-object pre-warm — delivering **`1,576 tok/s`** at 2K (`+16.4%` vs G4), **`1,506 tok/s`** at 32K (`+20.3%`), **`1,135 tok/s`** at 128K (`+19.9%`), and **`+65.2%`** on cold 27-token prompts (`0` WDDM TDR resets through 490K).
- **Decode & Verify Kernels (`GLIMMER_FUSE_FFN_WMMA=1`, `GLIMMER_ATTN_SPLIT_W16=1`, `GLIMMER_WIN_POLL_WAIT=1`, `GLIMMER_SMALL_COPY=1`, `NWAVES=4` Split-K & Selective `pack2_shfl`, opt-in `GLIMMER_LM_SLC=1|2`, `GLIMMER_WMMA_DWORDX4=1`):** Fixed fused FFN gate+up→`Q8_1` (`-INF`/NaN sanitized), upgraded Split-K pair/triple/single WMMA grids to `NWAVES=4` (`BN=64`) with selective `permlanex16` `pack2_shfl` on VALU/LUT quants (`Q3_K`/`IQ4_XS`/`RP_Q4_IQ3XXS`), paged `w16` Split-KV, 0-ULP parallel reduce & Wave32 QK-RoPE-KV, polled mapped-fence sync (`poll_fence_wait`), compute-stream `k_small_copy_4`/`k_small_copy_5`, `k_top64_s1` fast prefilter, opt-in non-temporal SLC persistent `lm_topk` (`GLIMMER_LM_SLC`), and opt-in 32-lane cooperative 128-bit raw-buffer staging (`GLIMMER_WMMA_DWORDX4=1` for 16B-aligned blocks).
- **1-Sync Super-Graph (`T=16` & Opt-In `T=32`), `GLIMMER_BCO=1` Coalesced/Packed Prefill, Async Pinned RAM-KV Ring & Prefix-First Serve (`9201651af`):**
  - **`GLIMMER_BCO=1` + Packed Multi-Slot Warm Prefill + SWA Checkpoints (`GLIMMER_SWA_CHECKPOINT=1`):** Fire-and-forget `BCO`/`BCOK` wire protocol (Muse image requests excluded, zero `ERR BCO:` stdout desync), lockstep-to-LCP shared cold prefill collapsing 7 simultaneous 18K cold agent launches from **`81 s → 12 s` (`6.75×` faster, `10,679 tok/s`)**, packed multi-slot warm-delta/suffix prefill sharing dense GEMMs with per-segment paged attention, and mid-prefill 16K/LCP host-RAM SWA snapshots.
  - **Prefix-First Aged Admission, Eviction Hysteresis & Multi-Agent Reasoning Restoration (`STRATA_ADMIT_PREFIX_FIRST=1`, `GLIMMER_EVICT_HYSTERESIS=2`, `GLIMMER_SNAPSHOT_PROTECT_HOT=1`, `GLIMMER_SWA_SNAPSHOTS=64`):** Starvation-free pure-FIFO aged-waiter + preslot-follower admission in `server.py` (propagated via `apply_cfg_server_env()`), idle-slot eviction hysteresis (`pick_idle_evict_order`), second-chance hot/boundary SWA snapshot protection, and canonicalized tool-argument / ATEM+Qwen reasoning restoration (**`0/115`** genuine `reasoning not restored` misses across live R4+R5 multi-agent runs).
  - **64 MiB Async Pinned RAM-KV Staging Ring (`GLIMMER_RAM_KV_STAGE_MIB=64`, `GLIMMER_RAM_KV_ASYNC=1`):** Double-buffered `2×32 MiB` portable pinned host staging ring + dedicated `ram_kv_stream` overlapping Tier-1 RAM KV spills/restores while keeping `RamKvPage::bytes` pageable for Windows WDDM safety (`-5.95 GiB` peak host RAM in live 7-agent replay).
  - **Opt-In `BatchZeroSync T=32` (`GLIMMER_BATCH_SPEC_MAX_T=32`, `GLIMMER_FUSE_FFN_WMMA_T32=1`) & `SAM → Tree-16` Graft (`GLIMMER_DFLASH_GRAFT=1`):** Full 32-row `BatchZeroSyncMeta`/`Out` super-graph + `k_batch_zs_knapsack_scatter` (`B=2..8`) and bounded root-only depth-1 distinct sibling grafting from `CompactSam::match_all` into `k_dflash_selector_tree16` (preserving exact Leviathan marginal `p`).
- **Lossless Stochastic Leviathan DFlash-2, Exact Top-64 & Opt-In Tree-16 / Online Calibration (`GLIMMER_DFLASH_STOCHASTIC=1`, `GLIMMER_VERIFY_SPLIT=1`, `GLIMMER_SOLO_ZERO_SYNC=1`, opt-in `GLIMMER_DFLASH_TREE=1`, `GLIMMER_DFLASH_ONLINE_CAL=1`):** Exact stochastic drafting with bit-exact 2-stage Split-Top64 verification (including sub-`sat_lim` `tanhf` rank-K boundary rescan), opt-in 16-node lossless DFlash-2 Tree verification (`+23.1%` prose / `+31.4%` edit greedy `T=0`), opt-in causal EWMA online temperature calibration, and full-vocab Golden-36 KLD + 204.8K-trial GPU G-test GoF verification ([tools/glimmer_kld_verify.py](tools/glimmer_kld_verify.py), [tools/bench/glimmer_eval_corpus.json](tools/bench/glimmer_eval_corpus.json)).
- **Lossless Tile-Repack Suite (`RP_Q8_T16`, `RP_T16_*`), Opt-In Adaptive Tree-16 & Tier-0 VGPR KV Prefetch (`a3582cad9`):**
  - **Phase 1 `RP_Q8_T16` (`kQtRpQ8T16=62`, default ON, rollback `GLIMMER_Q8_T16=0`):** 16-row coalesced `Q8_0` KV weight layout (`52` matrices repacked in both paged and solo startup paths, `544 B/tile`, `0` spills across `68` 4-arch kernel records) with canonical reduction-order parity on mixed/partial fallbacks.
  - **Phase 2 `RP_T16_*` (`kQtRpT16*` `54..61`, default ON, rollback `GLIMMER_TILE_REPACK=0`):** Direct-on-load 16-row coalesced tile repacking across `Q2_K`/`Q3_K`/`Q4_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS` (`354` matrices direct-repacked, **`-138.8 MiB` net VRAM** on `IQ3_S`), with dynamic raw-GGUF eviction fallback (`replace_gpu_alloc` + graph rebuild) preserving canonical unsplit FP32 reduction order (`0` spills across `1,792` 4-arch compiler records and `448` `gfx1100` ELF/disasm kernels).
  - **Phase 3 Opt-In Adaptive `T=1.0` Tree-16 & Slot-Safe `BGEN B=1` (all default OFF):** `GLIMMER_DFLASH_TREE_ADAPT=1`, `GLIMMER_DFLASH_TREE_SHARP=<0.15..2.0>`, `GLIMMER_DFLASH_TREE_ALPHA`, and `GLIMMER_DFLASH_TREE_BATCH1=1` (paged+SWA `k_compact_tree_kv` slot-safe compaction, verified with `slot=5` & `RESUME=106` isolation and `204,800`-draw GPU Monte Carlo GoF `p>0.01`, `KL_debias<=1e-4` at `sharp=0.55`).
  - **Phase 4 Opt-In Lossless VGPR KV Prefetch (`GLIMMER_ATTN_KV_PREFETCH=1`, default OFF; enabled in Batch-8 config):** Software-pipelined VGPR `ku/vu` tile prefetch in `Q8_0`/`Q4_1` Split-KV WMMA kernels (`0` extra LDS, `0` spills across `32` 4-arch records / `8` `gfx1100` ELF kernels, `2,560/2,560` W16-active bitwise `tier0` exact `KL=0`), gaining **`+1.02%`** (`-0.437 ms/r`) at 128K solo and **`+0.16%..+0.52%`** with lower `p95` across `B=4/7` batch. *(Note: `ds_bpermute` cooperative KV loads regressed 8/8 GPU workloads on RDNA3 and were reverted cleanly; `GLIMMER_KV_SPLITS_SWA=24` fails Tier-1 KLD due to 52-layer FP16 `s_p` split-local norm rounding and stays default OFF as a clearly labeled non-lossless experiment.)*
- **Lossless `0-ULP` RDNA3 Prefill Stack (`9b11dace1`, all 5 winners default ON with explicit rollback):**
  - **88 MiB Single-Panel L3 Tile Pool (`GLIMMER_PREFILL_TILE_MIB`, default `88 MiB` on discrete `>= 19 GiB` GPUs; `< 19 GiB` / UMA stays `32 MiB`; rollback `GLIMMER_PREFILL_TILE_MIB=64`):** Cuts FFN tile passes from `4 → 3` (`6,912` / `2,304` rows = `87.75 MiB` inside 96 MiB Infinity Cache L3) and lets the `82.875 MiB` SWA-snapshot bulk transfer fit without chunk splitting (`+24 MiB` VRAM, keeping all `11,264` paged KV pages intact).
  - **Fused RMSNorm → BF16 (`GLIMMER_PREFILL_NORM_BF16`, default ON, `=0` rollback):** `launch_rmsnorm_bf16` & `launch_residual_rmsnorm_bf16` emit BF16 activations directly for prefill GEMM inputs (`T > 64`), eliminating separate FP32→BF16 conversion passes.
  - **Fused Dual-Panel QKV (`GLIMMER_PREFILL_FUSE_QKV`, default ON, `=0` rollback):** `k_hip_wmma_dense_128x128_dual` packs `wq` (`4096`) + stacked `wkv` (`512`) into one `58.5 MiB` contiguous BF16 panel (`T >= 128`), halving activation reads across Q/K/V projection.
  - **Fail-Closed Small-Grid `64×64` Dispatch (`GLIMMER_PREFILL_GEMM_OPT`, default ON, `=0` rollback):** `Bf16GemmCaller::TargetPrefill` strictly excludes Vision, batched decode, DFlash proposal, and all 3 draft tap-ingestion paths; routes low-CTA (`blocks <= 96u`) target prefill projections to `64×64` for higher CU occupancy.
  - **0-ULP `256×128` 8-Wave BF16 WMMA (`GLIMMER_PREFILL_WMMA_256X128`, default ON, `=0` rollback):** `k_hip_wmma_dense_256x128_8w<FusedSwiGLUBF16>` (`BM=256, BN=128, BK=32, GM=4`, `64×64`/wave, `30 KiB` LDS `BK+8` padding, `#pragma nounroll` + single-`b` streaming → `235` VGPRs on `gfx1100` / `204` on `gfx1201`, `0` spills across `48/48` 4-arch compiler records and `12/12` `gfx1100` ELF kernels), gated by `TargetPrefill && M >= 1024 && N >= 128 && (K & 31) == 0` so `M=512` (`c512`) avoids 96-CU tail-wave quantization.
- **Zero-rocBLAS HIP GPU Vision V3 & Multimodal Prefix/Image Cache (`--vision-mode gpu`, `GLIMMER_VISION_STREAM=1`, `--image-cache-mib`, `--image-cache-dir`, `--image-cache-disk-mib`):** Wave32 BF16 WMMA GEMM, 16-key LDS online-softmax ViT attention (`attn_err=5.96e-08`), single-layer streaming weight buffer (`0 MiB` permanent VRAM / `0` WDDM spill), image-digest-keyed Radix multimodal KV prefix reuse, and persistent RAM + disk vision embedding cache — **`5.45 s` cold / `0.31 s` warm** on OCR (`46.5×` vs CPU on 1080p).

### Building `strata-glimmer` on Windows (TheRock ROCm 10.2 / HIP 7.17 / `gfx1100`)

```powershell
cmake -S engine/src/glimmer -B build-glimmer-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build-glimmer-gfx1100 --target strata-glimmer glimmer_hip_tests glimmer_suffix_test glimmer_protocol_tests
.\build-glimmer-gfx1100\glimmer_hip_tests.exe      # 37/37 PASS (0 kernel register spills)
.\build-glimmer-gfx1100\glimmer_suffix_test.exe    # ALL PASSED
.\build-glimmer-gfx1100\glimmer_protocol_tests.exe # ALL PASSED
```
*(4-arch compile verified clean with `--offload-arch=gfx1031 --offload-arch=gfx1100 --offload-arch=gfx1151 --offload-arch=gfx1201` through `9b11dace1`; `v0.2.47` merge `b2516196e` verified `37/37` HIP tests, `768/768` bitwise FP32 exact `KL=0`, and `4/4` 0-spill WMMA kernels; KLD/GoF verification harness in [tools/glimmer_kld_verify.py](tools/glimmer_kld_verify.py).)*

### Recommended RX 7900 XTX Production Configs (Port `8093`, LAN `0.0.0.0:8093`, Official `T=1.0, top_p=0.95, top_k=64`)

1. **ISTA `GSQ-RCO-IQ3_S` Batch-8 Multi-Agent 512K (`s4b_bco_ramkv`, default multi-agent profile):**
   - **CLI args:** `--model <path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf> --draft <path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf> --mmproj <path/to/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf> --vision-mode gpu --ctx 524288 --parallel 8 --kv q4_1 --kv-swa q8_0 --suffix 1 --image-cache-mib 4096 --image-cache-dir <path/to/image-cache> --image-cache-disk-mib 8192`
   - **Server settings:** `"host": "0.0.0.0"`, `"port": 8093`, `"drafting": "dflash2"`, `"reasoning_effort": "high"`, `"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}`, `"tool_name_case": "fold"`, `"shell_loop_feedback": true`, `"opencode_idle_guard": true`.
   - **Footprint:** `21.37–21.39 GiB` peak live VRAM / `23.3–25.1 GiB` peak host RAM at `541K–640K` combined held KV across 7 simultaneous agents (`0` WDDM TDRs, `0` OOMs). `B=1` solo inside `--parallel 8` dynamically expands to full `offer_k=15` (`V=16`) with zero solo regression (`130.75 tok/s` mean / `191.1` audit). *(Note: `GLIMMER_BATCH_SPEC_MAX_T=32` and `GLIMMER_FUSE_LM_TOPK`/`GLIMMER_LM_SLC` remain opt-in — controlled A/B showed `s4b_bco_ramkv` wins on both solo `B=1` and 7-agent divergent swarms under `T=1.0`.)*

   **Champion Batch-8 `env` flags (`s4b_bco_ramkv` + Lossless Tile-Repack `a3582cad9` + Lossless Prefill `9b11dace1`):**
   ```json
   {
     "GLIMMER_WDDM_CHUNK_CAP": "2048",
     "GLIMMER_PREFILL_CHUNK": "2048",
     "GLIMMER_BATCH_PREFILL_CHUNK": "2048",
     "GLIMMER_WDDM_C1": "1536",
     "GLIMMER_WDDM_C2": "1024",
     "GLIMMER_WDDM_T2": "262144",
     "GLIMMER_INTERLEAVE_PREFILL": "1",
     "GLIMMER_INTERLEAVE_STEPS": "3",
     "GLIMMER_DENSE_BK": "32",
     "GLIMMER_PREFILL_FA_W16": "1",
     "GLIMMER_PREFILL_FA_V2": "1",
     "GLIMMER_PREFILL_FA_PRETILED": "1",
     "GLIMMER_PREFILL_FUSE_SWIGLU": "1",
     "GLIMMER_LAST_LAYER_FAST": "1",
     "GLIMMER_GPU_EMBED_PREFILL": "1",
     "GLIMMER_SHARED_PAGE_ATTN": "1",
     "GLIMMER_FUSE_REDUCE_Q8": "1",
     "GLIMMER_FUSE_Q_GATE": "1",
     "GLIMMER_FUSE_FFN_WMMA": "1",
     "GLIMMER_WMMA_SLC": "0",
     "GLIMMER_ATTN_WMMA_SPLIT": "2",
     "GLIMMER_PAGED_WMMA_SPLIT": "2",
     "GLIMMER_ATTN_SPLIT_W16": "1",
     "GLIMMER_KV_SPLITS_T16": "64",
     "GLIMMER_WMMA_SPLITK_WO": "1",
     "GLIMMER_GPU_SAMPLE": "1",
     "GLIMMER_BATCH_SYNC_CONSOLIDATE": "1",
     "GLIMMER_BATCH_ZERO_SYNC": "1",
     "GLIMMER_BATCH_DRAFT": "2",
     "GLIMMER_BATCH_DF_ADAPT": "1",
     "GLIMMER_BATCH_DF_ADAPT_K": "3",
     "GLIMMER_KV_POOL_CAP_TOKS": "720896",
     "GLIMMER_RAM_KV_MIB": "12288",
     "GLIMMER_RAM_KV_STAGE_MIB": "64",
     "GLIMMER_RAM_KV_ASYNC": "1",
     "GLIMMER_SWA_SNAPSHOTS": "128",
     "GLIMMER_SWA_SNAPSHOT_STRIDE": "32768",
     "GLIMMER_SWA_CHECKPOINT": "1",
     "GLIMMER_SNAPSHOT_PROTECT_HOT": "1",
     "GLIMMER_EVICT_HYSTERESIS": "2",
     "GLIMMER_BCO": "1",
     "STRATA_COALESCE_PREFILL": "8",
     "STRATA_COALESCE_TOKENS": "262144",
     "STRATA_COALESCE_DELTA_BUDGET": "1",
     "STRATA_COALESCE_MAX_SKEW": "4096",
     "STRATA_COALESCE_WAIT_MS": "25",
     "STRATA_COALESCE_SOLO_WAIT_MS": "20",
     "STRATA_COALESCE_MIN_REQS": "2",
     "STRATA_ADMIT_PREFIX_FIRST": "1",
     "GLIMMER_SUFFIX_MIN_DFLASH": "16",
     "GLIMMER_DFLASH_STOCHASTIC": "1",
     "GLIMMER_DFLASH_TEMP_SCALE": "1.0",
     "GLIMMER_DFLASH_TREE": "0",
     "GLIMMER_DFLASH_ONLINE_CAL": "1",
     "GLIMMER_VERIFY_SPLIT": "1",
     "GLIMMER_SOLO_ZERO_SYNC": "1",
     "GLIMMER_WIN_POLL_WAIT": "1",
     "GLIMMER_SMALL_COPY": "1",
     "GLIMMER_VISION_STREAM": "1",
     "GLIMMER_Q8_T16": "1",
     "GLIMMER_TILE_REPACK": "1",
     "GLIMMER_ATTN_KV_PREFETCH": "1"
   }
   ```
   *(Runtime rollback switches: set `"GLIMMER_Q8_T16": "0"` / `"GLIMMER_TILE_REPACK": "0"` for tile-repack rollback, or `"GLIMMER_PREFILL_TILE_MIB": "64"` and `"0"` on `GLIMMER_PREFILL_NORM_BF16` / `GLIMMER_PREFILL_FUSE_QKV` / `GLIMMER_PREFILL_GEMM_OPT` / `GLIMMER_PREFILL_WMMA_256X128` for prefill-stack rollback without rebuilding. All five `9b11dace1` prefill optimizations run default ON with zero env overrides required.)*

2. **ISTA `GSQ-RCO-IQ3_S` Solo 512K & Unbound `IQ4_XS` Solo 512K:**
   - Same solo flags (`WDDM_CHUNK_CAP=2048`, `PREFILL_CHUNK=2048`, `WDDM_C1=1536`, `WDDM_C2=1024`, `WDDM_T2=262144`, `DENSE_BK=32`, `PREFILL_FA_W16=1`, `PREFILL_FA_V2=1`, `PREFILL_FA_PRETILED=1`, `PREFILL_FUSE_SWIGLU=1`, `LAST_LAYER_FAST=1`, `GPU_EMBED_PREFILL=1`, `ATTN_WMMA_SPLIT=2`, `ATTN_SPLIT_W16=1`, `WMMA_SPLITK_WO=1`, `GPU_SAMPLE=1`, `FUSE_REDUCE_Q8=1`, `FUSE_Q_GATE=1`, `FUSE_FFN_WMMA=1`, `WMMA_SLC=0`, `SUFFIX_MIN_DFLASH=16`, `DFLASH_STOCHASTIC=1`, `DFLASH_TEMP_SCALE=1.0`, `DFLASH_TREE=0`, `DFLASH_ONLINE_CAL=0`, `VERIFY_SPLIT=1`, `SOLO_ZERO_SYNC=1`, `WIN_POLL_WAIT=1`, `SMALL_COPY=1`, `VISION_STREAM=1`, `Q8_T16=1`, `TILE_REPACK=1`, `ATTN_KV_PREFETCH=1`, with all five `9b11dace1` 0-ULP prefill optimizations active by default) with `--ctx 524288 --parallel 1 --kv q4_1 --kv-swa q8_0 --vision-mode gpu --suffix 1`. Unbound `IQ4_XS` Solo 512K smoke: **`1,488.9 pp / 149.8 dec tok/s`**, `18.22 GiB` device bytes (`< 22 GiB` committed).

### Verified RX 7900 XTX Benchmarks (`ISTA GSQ-RCO-IQ3_S` + `Unbound IQ4_XS`, 512K `q4_1`/`q8_0`)

*Commit provenance: ABBA campaign benchmarks measured on `552412f35` vs `5b4938bb4` (pre-warm & stability soak on `bb6513dbc`), followed by 6-agent final audit fixes, 4-arch compile, `29/29` unit tests, 12-suite KLD matrix, and live 4-subagent E2E on `01a776f76`.*

| Benchmark (RX 7900 XTX, Windows 11 ROCm 7.2) | Phase G4 Base (`5b4938bb4`) | **Campaign (`552412f35`/`bb6513dbc`)** | Gain / Notes |
|---|---:|---:|---|
| **Cold Short Prefill (`27` / `512` tok, pre-warm `bb6513dbc`)** | `273.3 / 1,055.2 tok/s` | **`451.5 / 1,190.6 tok/s`** | **`+65.2%` / `+12.8%`** (Pure `T=1` dec `+1.4%`) |
| **Solo Prefill (`2K / 16K / 32K / 64K / 128K / 128K Paged`)** | `1,354 / 1,292 / 1,252 / 1,119 / 946 / 946` | **`1,576 / 1,518 / 1,506 / 1,362 / 1,135 / 1,134`** | **`+16.4%` to `+21.7%`** (`128K` `N=1`) |
| **Solo `B=1` `T=1.0` Default Chain (Prose / Code / 16K)** | `60.3 / 173.6 / 117.2 tok/s` | **`79.0 / 210.8 / 146.8 tok/s`** | **`+30.9%` / `+21.4%` / `+25.3%`** (ABBA) |
| **Solo `B=1` `T=0` Opt-In Tree-16 (Prose / Edit)** | `78.0 / 85.7 tok/s` | **`96.0 / 112.6 tok/s`** | **`+23.1%` / `+31.4%`** (`GLIMMER_DFLASH_TREE=1`) |
| **`B=4` 48K Divergent (`T=0` · Prefill / Agg Dec / p95)** | `37.30 s / 322.0 / 41.6 ms` | **`31.69 s / 353.1 agg / 38.4 ms`** | **`+17.7%` pp · `+9.7%` dec · `-7.7%` p95** |
| **`B=4` 64K Shared (`T=0` · Prefill / Agg Dec / p95)** | `16.23 s / 408.7 / 40.1 ms` | **`13.47 s / 443.0 agg / 38.4 ms`** | **`+20.5%` pp** *(+14.8% vs steady A5)* · **`+8.4%` dec** |
| **`B=4` 64K Shared (`T=1.0` · Prefill / Agg Dec / p95)** | `15.69 s / 309.3 / 42.6 ms` | **`13.62 s / 339.9 agg / 40.7 ms`** | **`+15.2%` pp · `+9.9%` dec** (`48K div T=1`: pp `+16.9%`, p95 `-5.3%`) |
| **Stability Soak (`bb6513dbc`: 399K NIAH · 490K B=4 · OCR)** | — | **`625.8` tok/s (399K) · `548 pp / 153 dec` (490K)** | **5/5 PASS · 0 TDRs** · OCR `5.45 s` cold / `0.31 s` warm |
| **Quality & Cleanroom Gate (`01a776f76`)** | — | **`6/6` `tier0` bitwise (`KL=0`) · `29/29` tests** | `0/59` spills · 4-arch compile · `0` GGML/MMQ |
| **Live 4-Subagent T3 Code E2E (`01a776f76`, 32 Turns, `0` Err)** | `32.0` (G1–G3) / `25.2` (G3.5) | **`50.0` E2E** *(20.5K gen + **358K fresh pp** in `6.85m`)* · **`221.8 agg` live `B=4` @ `~395K` KV** | **`175.5 tok/s`** live solo tail @ `98K` ctx · **`92.5%`** warm median reuse (`97.5%–100%` @ `90–102K`) · `18.5 GiB` ded / `2.7 GiB` shr |

#### Sprints E–H Controlled Multi-Agent A/B Sweep (`9201651af`, `T=1.0, top_p=0.95, top_k=64`)

| Config | Solo `B=1` Mean (Audit) | 4-Agent Wall Out | 7-Agent Shared Wall / PF / ActDec | 7-Agent Divergent Wall / PF / ActDec | 7D Per-Slot Med | 7D Wall |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_p4_v2` (`P=4` base) | 125.83 (177.7) | 176.83 | 177.78 / 1157.8 / 296.8 | 110.35 / 1270.3 / 241.7 | 42.19 | 48.72 s |
| `cand6_p8_adapt3_il1_cal` (`P=8` zero-code) | 130.62 (190.4) | 181.46 | 195.21 / 1178.1 / 339.4 | 130.86 / 1328.9 / 337.2 | 29.56 | 41.08 s |
| `s0_newbin_p8` (`9201651af`, flags OFF) | **131.46** (191.8) | 180.21 | 195.48 / 1177.5 / 340.3 | 128.52 / 1320.2 / 324.7 | 31.00 | 41.83 s |
| `s1_bco_active` (`+BCO +Prefix1st +Ckpt`) | 131.28 (191.5) | 180.02 | **199.70** / 1223.4 / **356.6** | 132.77 / 1341.2 / 344.2 | 36.34 | 40.49 s |
| `s2_bzs32` (`+BZS T=32, K=7`, opt-in) | 131.08 (191.4) | 172.93 | 184.66 / 1189.1 / 306.8 | 123.89 / 1328.5 / 294.1 | 29.47 | 43.39 s |
| `s3_slc_ramkv` (`+LM_SLC=1 +RAM-KV`, opt-in) | 130.56 (190.1) | **184.07** | 196.66 / 1185.0 / 342.9 | 127.57 / 1319.5 / 319.0 | 29.87 | 42.14 s |
| **`s4b_bco_ramkv` (deployed champion)** | **130.75 (191.1)** | 178.06 | **199.14 / 1238.2 / 351.8** | **134.06 / 1342.1 / 352.9** | **53.04** | **40.10 s** |

#### Live 7-Agent Orchestrated T3 Code E2E Progression (`R2 P=4` → `R3 P=8` → `R5` Verbatim R3 Replay on `9201651af`)

| Live 7-Agent Metric (RX 7900 XTX, `T=1.0`, `0` Cancels) | R2 (`P=4` Base) | R3 (`P=8` Zero-Code) | **R5 (`P=8` + Sprints E–H, Verbatim R3 Prompts)** | R4 (`P=8` + E–H, Verify Swarm) |
|---|---:|---:|---:|---:|
| **Wall Span / Completed Turns** | 19.90 m / 91t | 14.25 m / 82t | **11.73 m (704 s) / 68t** *(-17.7%)* | 9.17 m (550 s) / 47t |
| **Cold 7-Agent Launch (`~125–128K` toks)** | Sequential | 81 s (`1,536 tok/s`) | **12 s (`10,679 tok/s` — `6.75×` via BCO)** | **12 s (`10,578 tok/s` — `6.75×`)** |
| **Fresh Prefill Rate (`metrics`)** | 1,052.0 tok/s | 1,157.7 tok/s | **1,209.1 tok/s (+4.4% vs R3)** | 1,234.4 tok/s |
| **Wall Fresh Prefill / Fresh Compute TPS** | 690.4 / 753.4 | 699.8 / 789.1 | **807.5 (+15.4%) / 883.6 (+12.0%)** | 890.4 / **949.8** |
| **Active Decode Agg TPS (est.) / Solo Tail `B=1`** | 181.5 / — | 239.3 / 59.3 *(92K)* | **244.8 (+2.3%) / 68.3** *(114K, peak 110.9)* | 229.7 / 64.8 *(121K, peak 108.6)* |
| **Full `B=7` Lockstep % of Active GPU Time** | 0.0% (`P=4`) | 79.9% (668/836 s) | **83.0% (572/689 s)** | 80.9% (436/539 s) |
| **Peak VRAM / Peak Host RAM / Peak Combined KV** | 20.8 / 23.6 GiB / 648K | 21.3 / 31.1 GiB / 686K | **21.4 / 25.1 GiB (-5.95 GiB) / 640K** | 21.4 / 23.3 GiB / 541K |
| **Genuine `reasoning not restored` Misses** | Multiple | 1 / 82 turns | **0 / 68 turns** *(100% restored)* | **0 / 47 turns** *(100% restored)* |
| **Marginal Wall Energy / VA Cost (`17.6¢/kWh`)** | 151.1 Wh / `$0.0266` | 111.6 Wh / `$0.0196` | **90.3 Wh (-19.1%) / `$0.0159`** *(T3 `$0.0172`)* | 72.7 Wh / `$0.0128` *(T3 `$0.0131`)* |

*Note: R5 replayed R3's exact 7 verbatim prompts on the updated working tree where Sprints E–H were already present, so agents took 68 turns (`568.5K` fresh prompt / `53.6K` output) vs R3's 82 turns (`598.3K` fresh / `76.4K` output); normalized rate improvements (`6.75×` cold launch, `+4.4%` fresh prefill, `+2.3%` active decode, `+12.0%` wall fresh compute) reflect engine speedup. R4 ran a read-heavy 7-agent verification swarm (15:1 prompt:output ratio).*

---

## Upstream `v0.2.44` / Engine `0.1.96` Sync & PR Wave Integrations (`52c5fe02f..050e9c5f1`)

Synced `q4-turbo-gfx1100` with `upstream/main` (`464a7bde8`, `v0.2.44` / Engine `0.1.96`) and integrated curated upstream PR Waves 1–3 alongside pi-harness branched-caching support:

- **Pi-Harness Branched Caching (`52c5fe02f`, `050e9c5f1`):** `GLIMMER_SWA_SNAPSHOT_STRIDE` stride-based SWA snapshot thinning ([snapshot_thinning.hpp](engine/src/glimmer/snapshot_thinning.hpp)), `strata_ephemeral` / `ephemeral=1` one-off non-retaining requests across both solo `GEN` and batched `BGEN` (leaving cached slot prefixes and Radix+SWA snapshots intact), and poor-reuse diagnostics.
- **Wave 1 — Serve & Muse Tool Calling (`59ea249b4`, `aeb110ec0`, `33a6e6b9b`):** `#11680` (`_PrefixTokenMemo` zero-regex bit-exact prefix memoization), `#11052` (cached literal-tag regex plans), Muse tool-calling bundle (`#11177` strict nested NaN/Inf/1e999, `#11300` `muse_exact_text`, `#12060` doubled tool names, `#11545` unclosed `edit` calls, `#11624` token-aware `MuseDialect.feed_token`, `#12043` incremental `_ArgTap` tool-arg streaming), `#12073` (Windows runtime memory guard & WDDM pinned slack), `#11537` (`cache_prompt=false`), `#11760` (`ignore_eos`, `STRATA_PROMPT_CACHE=0`, `reasoning_effort=none`), `#11650` (`_encode_lock` + `STRATA_MUSE_BURST_GRACE_MS`), `#11868` (`/v1/responses` assistant text between tool calls), `#11814` (vision reader startup check), `#12124` (`continue_final_message`), `#10907` (400 on empty `/v1/messages`).
- **Wave 2 — Glimmer HIP (`4f4e7adbd`, `6dd738620`, `db4ec25c1`, `050e9c5f1`):** Resident GPU ViT tower + projector (`#11672`) and Windows WDDM `kStreamReserveBytes=0` (`#11447`) composed with our `#11066` LDS-tiled online attention & WMMA BF16 GEMM plus unified aspect-ratio-preserving rectangular `compute_vision_grid`, elastic KV on-demand growth (`#11629`), `--draft-k 7` (`#11689`), smarter `SuffixDrafter` preemption gate (`#11758`), opt-in calibrated Tree-16 scalars (`#12041`: `GLIMMER_DFLASH_TREE_TAU/BETA0/BETA_DEEP`), opt-in `gfx11` register-resident `Q4_K` verify16 (`#11601`), and real `BYIELD` preemption + `RID` slot-queue isolation + picture-slot deadlock fix (`#11028`, composed with `GLIMMER_BCO=1`).
- **Wave 3 — NemoChonk HIP (`99a3a208b`, `f85c74323`) & Qwen4/Core HIP (`3aabc68e0`):**
  - *NemoChonk (`strata-nemochonk` + `ncx` HIP runtime):* `#12148` (Windows WDDM VRAM paging fix), `#11835` (elastic KV GPU TLB flush), `#11836` (`T>=2` GDP FMA parity), `#12029` (unnamed `<SPECIAL_n>` guard), `#12032` (`NCX_LATENT_Q8` native Q8_0 MoE latents), `#12037` (fused GDP `o_norm` int8 quant), `#11934` (fused `nc_wide_read_rmsnorm` int8 quant), `#11941` (fused `T=1..8` BF16 decode/verify GEMVs, null-guarded with `#12032`), `#11923` (3× multi-block `k_expert_combine`), `#11912` (bit-exact fused `lm_head` greedy argmax + DMTP-5 `DONTNEED`).
  - *Qwen4 / Core (`strata` `q4_lite`):* `#11185` (`gfx11` Q2_K/Q3_K FP16 WMMA fused prefill), `#10818` (`STRATA_ROUTER_FUSED=1` Wave32 HIP `NT=1..8`), `#11959` (prefill weight caches respect `--vram-reserve-mib`), `#11584` (Windows `STRATA_COMPLEMENT_PIN_GIB` tiered complement bound), `#11936` (`HC_Q8` default off on `gfx11`; opt-in `STRATA_HC_Q8=1`).

### Live RX 7900 XTX Verification (`050e9c5f1`, Engine `0.1.96`, Windows 11 ROCm 7.2)

- **Cleanroom & Builds (`4/4` `0.1.96` HIP binaries):** `strata-glimmer.exe`, `strata-nemochonk.exe`, `ncx` HIP runtime (`strata-nemochonk.exe`), and `strata.exe` (`q4_lite`) all built cleanly for `gfx1100`, passing `check_no_ggml.py --sources` (`0` problems) and `check_no_mmq.py` (`4/4` `bytes CLEAN`, zero MMQ symbols).
- **Test Suites:** `glimmer_hip_tests.exe` **`31/31 PASS`** (`0` failed, `0` skipped, `0` kernel register spills), `glimmer_protocol_tests.exe` **`5/5 PASS`**, `pin_by_need_cap_test.exe` **`ok`**, `file_expert_source_test.exe --tiered-complement` **`PASS`**, Wave 1–2 `terminal/serve` suite **`284 passed, 23,309 subtests passed`**.
- **Live `:8093` Server (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S`, `batch4` / `P=8`, `18.62 GiB` VRAM, `11,264` paged KV pages, `images=1`, `bco=1`, `rid=1`, `GLIMMER_SWA_SNAPSHOT_STRIDE=32768`):**

| Live Verification Check (`050e9c5f1`, RX 7900 XTX) | Measured Result |
|---|---|
| **Cold 5.8K Prefill + Solo Decode (`T=0.0`, 256 tok)** | **`1,577 tok/s`** prefill (`3,678 ms`) · **`266.7 tok/s`** decode (`960 ms`, `235/448` drafts) |
| **Warm 5.8K Prefix Reuse + Solo Decode (`T=1.0, top_p=0.95, top_k=64`)** | **`5,770/5,793` (`99.6%`) reused in `78.4 ms`** · **`95.0 tok/s`** decode (`177/1,159` drafts) |
| **Pi-Harness `strata_ephemeral=true` + `reasoning_effort="none"`** | `slot_held[0]: 6048 → 0` (non-retaining); follow-up reused **`5,632/5,785` (`97.4%`)** from Radix+SWA (`209.8 tok/s` dec) |
| **`cache_prompt=false` (`#11537`) & Streaming Tool Call (`#11624/#12043`)** | **`0/5,784`** reused on identical 5.8K prompt · **`11`** streaming tool-arg chunks assembling exact JSON |
| **Rectangular `640×480` GPU Vision (`23×17=391` tok, `GLIMMER_VISION_STREAM=1`)** | **`1.46 s`** cold GPU encode (`353/353` GPU ops, `2.05 s` e2e) · **`0.86 s`** disk hit · **`0.63 s`** RAM hit |
| **`B=4` Concurrent Burst (`4×4.57K=18,288` prompt, `512` gen, `T=1.0`, `BCO`+`RID`)** | **`875–876 ms`** prefill/slot · **`343.7 tok/s`** agg decode (`78.2–99.2`/slot) · **`98.5 tok/s`** wall out (`5.20 s` wall) |

### Glimmer Lossless Optimization Campaign (`1760a22f2 → a3582cad9`, Phases 1–5)

2-block interleaved ABBA (`4A vs 4B` medians, default lossless flags, RX 7900 XTX, `ISTA GSQ-RCO-IQ3_S`, Windows 11 ROCm 7.2) + full 7-layer validation sign-off:

| Workload (HEAD `1760a22f2` vs Final `a3582cad9`) | HEAD | **Final (`a3582cad9`)** | Delta | Latency / Quality Notes |
|---|---:|---:|---:|---|
| **Official `T=1.0` Solo (`prose / code / edit`)** | `73.45 / 181.62 / 268.65 t/s` | **`80.20 / 198.88 / 288.86 t/s`** | **`+9.20% / +9.50% / +7.52%`** | Solo pillar **`+8.74%`** (`-2.29..-2.71 ms/r`) |
| **Official `T=1.0` Long-Ctx (`32K / 64K`)** | `87.93 / 99.94 t/s` | **`93.35 / 105.09 t/s`** | **`+6.16% / +5.15%`** | Long-Ctx pillar **`+5.66%`** (`exact8=True`) |
| **Official `T=1.0` Batch (`B=4 64K sh / 48K div`)** | `377.68 / 277.23 agg` | **`409.10 / 300.73 agg`** | **`+8.32% / +8.48%`** | `p95`: `39.5→37.1` / `38.4→34.8 ms` |
| **Official `T=1.0` Batch (`B=7 sh / div`)** | `359.85 / 329.88 agg` | **`385.96 / 353.34 agg`** | **`+7.26% / +7.11%`** | Batch pillar **`+7.79%`** · **Composite `+7.40%` (3-pillar) / `+7.63%` (9-case geomean)** |
| **Greedy `T=0` Solo (`prose / code`) & `2K–128K`** | `83.81 / 268.25` · `120.10` (128K) | **`91.38 / 294.19`** · **`126.76`** (128K) | **`+9.03% / +9.67%`** · **`+4.57%..+8.44%`** | `2K–128K` prefill `+0.04%..+0.44%` (`1,673→1,172 t/s`); no-draft neutral (`-0.11%/+0.26%`) |
| **Greedy `T=0` Batch (`B=4 / B=5 / B=6 / B=7`)** | `398.3 / 379.1 / 376.1 / 378.8` | **`435.3 / 407.4 / 404.6 / 405.6 agg`** | **`+9.27% / +7.48% / +7.58% / +7.08%`** | Lower `p95` on every case (`-2.3..-3.2 ms`); `b4_48k_div +8.74%`, `b7_div +7.22%` |
| **Direct-HEAD 2-Pack Full-Vocab Tier-0 KLD** | — | **`12,800 / 12,800` bitwise exact** | **`KL = 0.000e+00`** | `ISTA IQ3_S` (`6,400`) + `Unbound IQ4_XS` (`6,400`) across all 5 modes incl. `32K/64K` (`200/200` greedy) |
| **Live 8-Subagent T3 Code Pi E2E (`--parallel 8`)** | — | **`8/8 PASS` · `111.85 tok/s` agg** | **`64.44%` @ `8/8` slots** | `322.54 s` span, `57` reqs, `85.72%` KV reuse, `0` errors/leaks/reasoning misses, `350.9 W` avg (`36.05 Wh` board) |
| **Long-Ctx Soaks, 8-Slot Burst & Sandboxed Eval** | — | **`399K` NIAH · `490K` `12.93M` FP32 finite** | **`0` WinEvent TDRs** | `8/8` engine slots mapped (`p50 51.45 / p5 46.96`, `255.4 agg`); WSL kernel-sandbox coding eval `4/8 vs 4/8` (`8/8` bitwise identical, `+7.7%..+8.7%` faster); `640×480` OCR verbatim; persistent Pi `[one-off]` recall PASS |

*Opt-in presets (all default OFF in engine; zero lossy defaults):*
- **Lossless Tier-0 `GLIMMER_ATTN_KV_PREFETCH=1`** *(enabled in Batch-8 config above)*: `2,560/2,560` W16-active bitwise `KL=0`, **`+1.02%`** (`-0.437 ms/r`) at 128K solo and **`+0.16%..+0.52%`** + lower `p95` across `B=4/7` batch.
- **Exact-Leviathan Adaptive Tree-16 `C4`** (`GLIMMER_DFLASH_TREE=1 GLIMMER_DFLASH_ONLINE_CAL=1 GLIMMER_DFLASH_TREE_ADAPT=1 GLIMMER_DFLASH_TREE_SHARP=0.60 GLIMMER_DFLASH_TREE_ALPHA=0.35 GLIMMER_DFLASH_TREE_BATCH1=1`): held-out code **`+23.35%` med / `+14.11%` pooled**, `BGEN B=1` slot-2 **`+6.13%` prose / `+25.74%` code pooled**, held-out prose `+10.05%` med / `-0.06%` pooled (all prose `+12.00%` med / `+4.04%` pooled); `T=0` code regresses `-27.73%`.
- **Non-Lossless Experiment `Split-KV CU-Sat Combo`** (`GLIMMER_KV_SPLITS_ALIGN=1 GLIMMER_KV_SPLITS_SWA=24 GLIMMER_ATTN_EFF_SPLITS=1 GLIMMER_ATTN_KV_PREFETCH=1`): `+2.0%..+7.3%` round-latency speedup at `2K–128K` solo, but **excluded from lossless qualification** (fails Tier-1 KLD: `KL_mean=1.57e-3, KL_max=0.1504, mflips(>=0.02)=21, 0 hi-conf flips, 10/36 greedy`).

### Glimmer Lossless `0-ULP` Prefill Campaign (`b53ea0e42 → 9b11dace1`)

2-block interleaved ABBA (`4A vs 4B` medians, default-ON empty `{}` prefill overrides vs HEAD `b53ea0e42`, RX 7900 XTX, `ISTA GSQ-RCO-IQ3_S`, Windows 11 ROCm 7.2) + full 7-layer validation & live 8-subagent varied-complexity T3 Code Pi E2E:

| Workload (HEAD `b53ea0e42` vs Default-ON `9b11dace1`) | HEAD (`b53ea0e42`) | **Default-ON (`9b11dace1`)** | Gain / Delta | Exact IDs / Notes |
|---|---:|---:|---:|---|
| **Prefill `2K / 16K / 32K` (`c2048`, 2-block ABBA)** | `1,653.6 / 1,561.3 / 1,494.5 t/s` | **`1,775.4 / 1,670.9 / 1,593.5 t/s`** | **`+7.37% / +7.02% / +6.62%`** | `100%` exact (`-85 ms / -688 ms / -1.36 s`) |
| **Prefill `64K / 128K` (`c2048/c1536`, 2-block ABBA)** | `1,374.7 / 1,173.0 t/s` | **`1,456.3 / 1,217.9 t/s`** | **`+5.94% / +3.82%`** | `100%` exact (`-2.67 s / -4.11 s`) |
| **Prefill `16K` Chunk-512 (`c512`, 2-block ABBA)** | `1,182.1 t/s` | **`1,322.9 t/s`** | **`+11.92%`** | `100%` exact (`-1.48 s`; `M >= 1024` preserves `c512`) |
| **Deep-Ctx `256K / 399K` (`+C2=1024/T2=262144`, single-pair)** | `835.6 / 616.8 t/s` | **`939.0 / 725.4 t/s`** | **`+12.37% / +17.61%`** | **`32/32`** exact SHA-256 (`-34.55 s` / **`-99.17 s`**), `0` TDRs |
| **Decode Non-Regression (`T=0` Solo `prose/code/edit`)** | `91.90 / 292.93 / 105.36 t/s` | **`91.89 / 293.80 / 104.93 t/s`** | `-0.01% / +0.30% / -0.40%` | `100%` exact IDs (zero decode regression) |
| **Batched `B=4 64K sh` / `B=7 sh` (`T=0` ABBA)** | `438.0 / 404.7` (`13.33 / 13.74 s` pf) | **`438.5 / 404.6`** (**`12.43 / 12.83 s` pf**) | **`+0.11% / -0.03%` dec · `+6.79% / +6.60%` pf** | Faster multi-slot prefill with neutral decode |
| **Direct-HEAD 2-Pack Full-Vocab Tier-0 KLD (`{}` env)** | — | **`13,056 / 13,056` bitwise exact** | **`KL = 0.000e+00`** | **`2.638B`** FP32 logits (`ISTA IQ3_S` + `Unbound IQ4_XS`, solo/paged8/verify16/batch4/decode1 + rollback, `204/204` greedy) |
| **`490K` (`501,752` tok) FP32 Finiteness & TDR Soak** | — | **`12,931,072 / 12,931,072` finite** | **`0` WinEvent TDRs** | `800.59 s` (`C2=1024/T2=262144`), `0` NaN/Inf, `64/64` finite LSE |
| **Live `:8094` Smoke (`23.25K` Cold / Warm / Bypass / Burst)** | — | **`1,620.7 t/s`** cold · **`37.1 ms`** warm (`99.97%` hit) | **`386.68×` prompt_ms / `173.20×` 1st-tok** | Explicit `"READY"`/`"CONFIRMED"`/`"BYPASS"` stop + streaming tool call + 8-slot burst `236.85 agg` (`8/8` peak decoding) |
| **Live 8-Subagent Varied-Complexity T3 Code Pi E2E (`:8093`)** | — | **`8/8 PASS` · `93` reqs · `5.03M` total tok** | **`91.16%` KV reuse · `100.74` agg wall out** | `557.6 s` span (`2×low, 2×med, 3×high, 1×xhigh`), `107K` max ctx, **`1,340.5 t/s`** `>=1K` fresh prefill (BCO cold **`3,668–4,649 t/s`**), **`8/8`** peak active & decoding slots, `61.44 Wh` active (`396.8 W` avg), `0` errors/leaks/recoveries |
| **Cleanroom, 4-Arch 0-Spill & Unit Gates** | — | **`37/37` HIP tests · `48/48` 0-spill · `12/12` 0-scratch** | `0` GGML/MMQ | Strictly 4 files under `engine/src/glimmer/hip/` (`+1,153/-64` lines) |

---

## Upstream `v0.2.47` / Engine `0.1.99` Sync & Track A/B/C 3-Engine Campaign (`fd5cde33a → b2516196e`)

Phased upstream merge (`v0.2.46 → v0.2.47`, `03bfd7fa6`, `648` commits since `464a7bde8`) + audited open PRs (`#12355`, `#12485`, `#12510`, `#12532`, `#12542`, `#12660`, `#12694`) + Track A/C lossless R&D across all three native `gfx1100` engines, independently reviewed and signed off (`PASS — CAMPAIGN SIGNED OFF`, Astra `max`):

- **Key Track A/B/C Engineering Changes:**
  - **Qwen4 `native_h11p_kernel` (`IQ3_S`/`IQ4_XS` FP16 WMMA Prefill, `51/51` zero-spill) + HIP Zero-Loan Tail Arena (`08ee48d09`):** Cuts MoE prefill compute `-62.5%`, reserves prompt buffers inside `xcache`'s contiguous `cudaMalloc` with a `4,608 MiB` Windows WDDM pre-cache headroom floor (`0` expert evictions, `0` post-cache `cudaMalloc`s), fixes upstream `A24.8` (`#11074`) co-read `kv_stage_to` OOB (`NaN` logits when followers exceed leader length), and guards multi-super-chunk `layer-major` under WDDM (`STRATA_LM_HIP_MULTI_SUPER=1` overrides).
  - **NemoChonk `ShadowCodec`, `nc_win_hip_wddm.cpp` & `ncx` PR `#12485` (`6ac61a752`, `b4fd54380`, `65d62b1f1`):** Wires line-number-stripped `ShadowCodec` suffix drafting (`+34.1%` code rewrites), links adapter-wide `D3DKMTQueryStatistics` WDDM guard (`3,584 MiB` margin preventing `286 tok/s` WDDM paging collapse → `~3,000 tok/s`), adds `STRATA_NC_COPY_STREAM_PRIO=1` + `GPU_MAX_HW_QUEUES=8`, and ports PR `#12485` `permlane16` DPP shuffles (`ncx_hip_dpp_test` `0/4096` max, `0/131072` FWHT, `6/6` zero-spill).
  - **Glimmer & Serve Preservation (`5597963b3`, `b2516196e`):** Preserves 100% of `9b11dace1` prefill defaults, `GLIMMER_WDDM_CHUNK_CAP`, HIP `bitplane_head` `768 MiB` guard, Pi-harness compatibility, PR `#12542` aspect-ratio `projected_rows`, and PR `#12510` Z1 idle-warmup KV-poison guard, plus opt-in periodic-tail switches (`STRATA_SUFFIX_PERIODIC`, `GLIMMER_SUFFIX_PERIODIC`).

### Same-Day 3-Engine Before vs After (`fd5cde33a` `0.1.96` vs `b2516196e` `0.1.99`, RX 7900 XTX, `repeats=3` Medians)

| Engine & Profile | Workload | `0.1.96` Base (`fd5cde33a`) | **`0.1.99` + Track A/B/C (`b2516196e`)** | Delta / Notes |
|---|---|---:|---:|---|
| **Qwen4 `P=1`** *(lossless `HC_Q8=0`, `HEAD_Q4=0`)* | Solo PP14K (eng / wall) · Prose `T=0.6` | `2,747.0` / `2,725.6` · `194.4 tok/s` | **`7,594.4` / `7,527.0`** · **`202.6 tok/s`** | **`+176.5%` (`2.76×`) PP** · **`+4.2%` dec** (`0` evictions) |
| **Qwen4 `B=5`** *(recommended lossless)* | Shared-14K PP · Div-3.5K PP · Decode `T=0.6` | `1,390.6` · `1,274.1` · `343.2` (`134.4` e2e) | **`4,226.0`** · **`1,454.3`** · **`328.6`** (`123.9` e2e) | **`+203.9%` (`3.04×`) sh-PP · `+14.1%` div-PP** (`p50=69.4`, `min=66.3`, `2,863–2,921 MiB` free VRAM) |
| **Qwen4 `B=6`** *(WDDM cliff reference)* | Shared-14K PP · Div-3.5K PP · Decode `T=0.6` | `1,357.9` (`61.85 s`) · `1,287.7` · `341.9` | **`2,847.8`** (`29.50 s`) · `894.2` · `331.4` (`70.6` e2e) | **`+109.7%` (`2.10×`) sh-PP**; `2,278 MiB` free `<2.8 GiB` WDDM cliff stalls co-read (`B=5` avoids) |
| **NemoChonk `P=1`** *(512K, MTP `d=3`, `--lookup 3`)* | Solo Prose `T=0.7` · Code Rewrite `T=0` · PP12.4K | `96.7` · `112.2` · `3,047.1` | **`102.6`** · **`150.4`** *(peak `157.4`)* · `2,936.9` | **`+6.1%` prose** (`COPY_STREAM_PRIO=1`) · **`+34.1%` code rewrite** (`ShadowCodec`) |
| **NemoChonk `B=4`** *(512K, MTP `d=3`)* | Shared-12K PP · Div-3.1K PP · Decode `T=0.7` | `5,958.3` · `2,588.8` · `190.5` (`162.1` e2e) | `5,928.0` *(r2 `6,076`)* · `2,571.0` · **`192.6`** (`163.8` e2e) | **`+1.1%` dec** (peak `195.6`, `p50=51.2`, `min=48.9`) — further lifted to **`198.8` warm / `202.4` peak** in Phase 14 (`d0552558a`) |
| **Glimmer `B=1` / `B=8`** *(512K, `q4_1`/`q8_0`)* | Solo PP12.2K · Code Rewrite · `B=8` Sh-PP / Dec | `1,667.4` · `566.9` · `4,411.9` / `424.3` | **`1,667.5`** · **`570.6`** · **`4,414.3` / `425.4`** | 100% preserved across `v0.2.47` (bit-exact rewrite SHA, `p50=59.5`, `min=55.6`) |
| **Verification Gates (`b2516196e`, Astra `max` PASS)** | Cleanroom · Unit Tests · Spills · Parity | — | **`10/10`** Cleanroom · **`9/9`** C++/HIP suites · `0`-spill `h11p`/`dpp`/WMMA | Glimmer **`768/768` `KL=0`** · NemoChonk **`64/64` top-1** (`1.64e-6` KL) · Qwen4 **`8/8` top-1** (`1.434e-4` 5-long-prompt KL, `0` non-finite) |

---

## Syncing With Upstream

```bash
git fetch upstream
git checkout q4-turbo-gfx1100 && git merge upstream/main
```
