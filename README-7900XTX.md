# Strata-7900XTX (`q4-turbo-gfx1100`)

RX 7900 XTX (`gfx1100` / RDNA3 Wave32, 24 GiB VRAM) + Ryzen 9 9900X (`~64 GB/s` DDR5, 64 GiB RAM, Windows 11 ROCm 7.2 HIP WDDM) optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (synced through **`v0.2.38` / Engine `0.1.90`**), covering three native `gfx1100` engines on one branch:

1. **Mistral 5 NemoChonk-Nano-95B-A7B MXFP4 (`strata-nemochonk`, Phase 13 complete)** — 512K context, 4-slot hybrid Solo-MTP + Continuous Batching (`199.5 tok/s` B=4 @ 32K, `122.5` greedy / `117.0` sampled Solo MTP peak, `3,191` / `3,286 tok/s` 16K/32K prefill, `28.5 s` Direct-IO cold load, lazy BF16 GPU vision, 116-req 4-subagent E2E verified up to `410K` ctx).
2. **Meta Muse-Glimmer 1.5 30B (`strata-glimmer`, `v0.2.38` + `gfx1100` Phases G1–G4)** — 100% VRAM-resident 30B dense + batched/stochastic DFlash-2 at **512K context** (`q4_1` global / `q8_0` SWA, zero WDDM spill via direct-on-load `IQ3_S` repack + D3DKMT guard): **`120.6` code / `72.9` prose / `303.1` edit tok/s** solo at official `T=1.0, top_p=0.95, top_k=64` (`117.9` solo / `197.5 agg` 64K shared / `152.3 agg` 48K divergent / `83.8 agg` 490K on `--parallel 4`), **`78.6` effective E2E tok/s** across live 4-subagent 58-turn (`60,033` tok, `137.4K` ctx, `99.999%` KV reuse, `0` errors) verification, **Unbound `IQ4_XS` Solo 512K** (`84.2` code / `80.9` prose `T=1.0`, `21.9 GiB` committed), and **`46.5×` faster zero-rocBLAS HIP GPU Vision V3** (`512.5 s -> 11.0 s` cold, `1.14 s` warm, `0 MiB` permanent weight VRAM). See [docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md](docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md).
3. **Qwen4-35B-A3B (`strata` `q4_lite`, Pure `Q6_K` Head, Engine `0.1.90`)** — 100% lossless 6-slot 256K elastic INT8 KV (`10,240/10,240` experts VRAM-resident, zero evictions, `~2.15 GiB` free VRAM), layer-major coalesced multi-slot prefill (`STRATA_LM_HIP`, `STRATA_COALESCE_PREFILL=6`), slim batch slots + in-slot reads, MTP `1207` + step-by-step early stop + coupled Gumbel / suffix-v3, SSD conversation streaming with `WindowsSegmentPoolOs`, opt-in agent loop guards, and Waves 1–12 / A–D + PRs `#10777/#10779/#10787/#10584/#10741/#10780/#10776`.

## Branch Layout

- `q4-turbo-gfx1100` *(default)* — Unified RX 7900 XTX (`gfx1100`) branch: Mistral 5 NemoChonk Phase 13 (`engine/src/nemochonk/`), Meta Muse-Glimmer 1.5 (`engine/src/glimmer/` with `gfx1100` HIP fixes & GPU vision), Qwen4 `0.1.90` (`q4_lite` Wave 1–12 + Waves A–D + open HIP PR integrations), opt-in AVX-512 CPU offload paths, opt-in shell/read-only/OpenCode loop guards, and SSD-swap stack.
- `main` — Clean mirror of `upstream/main` (`Niko1221/Strata`) for rebasing and upstream syncs.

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

## Recommended RX 7900 XTX Production Configuration (`Qwen4-35B-A3B` IQ3_S, 6-Slot 256K + MTP `1207`)

**Key CLI args:**
`--kv int8 --kv-resident 8192 --ple-io mmap --max-context 262144 --prefill 8192 --vram-reserve-mib 1024 --spec 8 --spec-min-p 0.5 --lookup-max-t 16 --lookup-sizes 10,12,16 --conversation-cache-mib 6144 --conversation-cache-min-free-mib 8192 --ssd-experts --vision`
(using the original `Qwen4-35B-A3B` `IQ3_S` weights with shared `IQ4_NL` PLE table, `"qwen4_mtp": "<path/to/mtp-rt-1207>"`, `"qwen4_mtp_mode": "auto"`, `"qwen4_mtp_spec": 8`, and elastic CPU vision).

**Server & sampling settings:**

```json
{
  "parallel": 6,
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
- **Parallelism:** Check `/props` → `total_slots` (`6`). An external orchestrator can dispatch up to **6 concurrent workers** (`6 → 6`); a local Qwen 4 orchestrator holds 1 slot itself (`6 → 5` workers).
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
  "STRATA_HC_Q8": "1",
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
  "STRATA_COALESCE_PREFILL": "6",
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

> **Why 6 slots (`parallel: 6`) + `--prefill 8192 --kv-resident 8192 --ple-io mmap` + `STRATA_SLOT_READ=1` + `STRATA_SPEC_PROB_GATE=top` is the RX 7900 XTX sweet spot:** Earlier `--batch 6` runs with `--prefill 16384 --kv-resident 16384 --ple-io ram` left only `914–1,011 MiB` free VRAM (below `Prefill::run_multi`'s `960 MiB` Windows-HIP super-chunk guard, causing `0/7` live swarm `BCO` coalescing) and locked `33.7+ GiB` RAM. Combining **`--prefill 8192`** (`+952 MiB` VRAM, prompt buffers `2.35 → 1.42 GiB`), **`--kv-resident 8192`** (`+500 MiB` VRAM, `73.0%` VRAM hit rate even at 64K with zero quality loss), **`--ple-io mmap`** (`-10.2 GiB` working-set RAM, `-13.7 s` faster cold boot, zero steady-state slowdown vs `-30.3%` B5 loss with `direct`), and **`--conversation-cache-mib 6144` / `STRATA_PARK_SEGPOOL_MIB=1024`** (`-10 GiB` peak cache RAM backed by `STRATA_SPILL_STREAM=1`) unlocks **full 6-slot production with `~2,156 MiB` free VRAM** (`+1,196 MiB` above `BCO`'s `960 MiB` floor → **`5/5` `BCO` coalesced prefills at `31,001 tok/s`**), **`26.4 GiB` working-set RAM** (`-7.3 GiB` less than old Batch 5!), **`14.5 s` cold start**, **`592–606 agg tok/s`** batched decode, **`268.5 tok/s`** solo decode, and **`8,725 pp / 223.2 dec`** at 64K — all with Pure `Q6_K` LM Head (`STRATA_HEAD_Q4=0`), `10,240/10,240` resident experts, `no loan` dedicated prompt buffers, `STRATA_SLOT_READ=1`, and exact `STRATA_SPEC_PROB_GATE=top`. Use `parallel: 5` with the same headroom flags if you want **`2,660 MiB` free VRAM / `23.5 GiB` RAM WS** and faster per-slot 16K decode (`101/slot` vs `90/slot`). Even `--batch 8` now fits `no loan` dedicated prompt buffers (`8.8K` prefill, `659 agg tok/s`), though `1,148 MiB` free VRAM still triggers occasional 8-way `BCO` declines. Set `"STRATA_HEAD_Q4": "1"` only if you need an extra `+125 MiB` VRAM.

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

## Mistral 5 NemoChonk-Nano-95B-A7B MXFP4 (`strata-nemochonk`, Phase 13)

Dedicated zero-GGML HIP + AVX-512 engine (`engine/src/nemochonk/`, commits through `ecfcc024a`) tuned for hybrid 24 GiB VRAM + 64 GiB DDR5 (`~64 GB/s`) on RX 7900 XTX + Ryzen 9 9900X:

### Phase 9–13 Engineering Highlights (Default-ON on `gfx1100`, Zero Stale Env Overrides Needed)
- **Logical VRAM Arena & 4K-Paged DSA KV (Phase 9B.4 / 11 / 12A):** Dynamic 4K-paged Q8_0 KV + Q8_0 indexer cache sharing VRAM with the resident expert cache (~4,558–4,630 / 14,848 experts resident, ~31%), bounded 4K MTP KV ring (`MTP_ARENA_MAX=64`), deferred arena refill, and in-place multi-slot prefix rewind.
- **Single-Submission GPU<->CPU Decode Mailbox & Dedicated 10+1+1 Pinning (Phase 9B.2 / 12B / `2aaba159c`):** Lock-free coherent 64B-aligned GPU<->CPU cold-expert handoff with 10 physical Zen 5 decode workers + 1 dedicated GPU/HTTP host core + 1 OS spare core, pinned `h_argmax_id`, and compute-queue row scatter.
- **Hybrid Split-64 Column-Major MXFP4 W2 (Phase 13A):** ReLU² produces ~84% exact-zero activations; CPU column-major zero-skip cuts `pool_compute` by **`-40.8%`**, paired with 3.5 µs GPU repack + row-major `unsafeAtomicAdd`.
- **Native RDNA3 WMMA Chunked WY GDP Prefill, Dynamic `IDX_TILE` & 4×8 PCIe Staging Ring (Phase 10B / 10C / 13B / 13C):** Wave32 WMMA Chunked WY GDP prefill (**`1.93×`** kernel speedup, `1.678 -> 0.871 ms`), dynamic `IDX_TILE` (**`-34.9%`** `DsaIdxAttn` at PP16K, `688.8 -> 448.1 ms`), calibrated CPU/PCIe cold-expert prefill split + 4×8 staging ring (**`-76.6%`** `exposed_wait`, `1,705 -> 399.4 ms`), RDNA3 WMMA MQA decode, and 256-CTA F32 router GEMV.
- **Windows Direct-IO GGUF Loader (`FILE_FLAG_NO_BUFFERING`, Phase 13C):** 4 MiB sector-aligned bounce reader bypasses the Windows Standby File Cache, cutting 52+ GB cold model load from **`66–82 s` -> `28.5 s`** (**`-60.9%`**) with zero pagefile eviction.
- **Dynamic Any-Slot Solo MTP Handoff, Auto Decode Promo Cap (1/4) & Opt-In Confidence Early-Stop (Phase 11 / 13D):** Any active slot automatically switches to Solo MTP (`d=3` + lookup `3`) when concurrent streams drop to 1; automatic `step_promo_cap` (`1` solo, `4` batched `B>=2`) warms VRAM hit rate `63.4% -> 70.4%` in 128 steps (**`+19.5%`** on `B=4 32K`); opt-in `STRATA_NC_MTP_CONF_STOP=0.70` (`nc_argmax_conf_f32`) lifts greedy solo peak to `122.5 tok/s` (`-O` default OFF).

### Building `strata-nemochonk` on Windows (ROCm 7.2 / HIP `gfx1100`)

```powershell
cmake -S engine/src/nemochonk -B build-nemochonk-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DNEMOCHONK_HIP=ON `
  -DSTRATA_BUILD_TESTS=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build-nemochonk-gfx1100 --target strata-nemochonk nc_unit_test
```

### Recommended RX 7900 XTX Production Config (`strata-nemochonk` Phase 13)

All Phase 9B–13 optimizations are **default-ON** in the binary (leave `STRATA_NC_*` env vars unset; optionally set `STRATA_NC_MTP_CONF_STOP=0.70` for greedy-heavy solo coding). Launch at **High** process priority:

**Batch-4 Hybrid Solo-MTP + Continuous Batching (`--parallel 4`, default multi-agent profile, port `8092`):**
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

**Solo MTP 512K (`--parallel 1`, maximum single-stream VRAM residency):** identical flags with `--parallel 1`.

### Verified Phase 13 Benchmarks (RX 7900 XTX 24 GB + Ryzen 9 9900X ~64 GB/s DDR5, `Q8_0` KV & Indexer, 512K Ctx)

| Benchmark / Workload | Pre-12 / Phase 10 | Phase 13 Default | Phase 13 Opt-In / Notes |
|---|---:|---:|---|
| **Batch-4 Decode (`B=4 @ 32K`, 512 gen tok)** | `151.4 tok/s` *(Pre-12)* | **`199.5 tok/s`** (`49.9/str`) | `+31.8%` vs Pre-12 · `70.4%` VRAM hit (auto promo cap=4) |
| **Batch-4 Decode (`B=4 @ 4K`, 512 gen tok)** | `151.4 tok/s` *(Pre-12)* | **`179.2 tok/s`** (`44.8/str`) | `+18.4%` vs Pre-12 |
| **Solo MTP Decode Sampled (`t=0.7`, 2K / 4K / 16K)** | `— / 95.5 / 84.8` *(P10)* | **`117.0 / 99.1 / 95.7 tok/s`** | `103.9` mean · **`+12.9%` vs P10 @ 16K** |
| **Solo MTP Decode Greedy (1K / 2K / 4K / 16K / 32K)** | — | **`99.1 / 103.6 / 92.7 / 92.1 / 97.3`** (`97.0` mean) | Opt-in `CONF_STOP=0.70`: **`122.5`** @ 2K, **`100.0`** @ 32K (`101.6` mean) |
| **Solo Prefill Scaling (2K / 4K / 16K / 32K)** | `2,012 / 2,699 / 2,965 / —` *(P10)* | **`1,766 / 2,609 / 3,141 / 3,251 tok/s`** | Peak **`3,191`** @ 16K / **`3,286`** @ 32K (`B=4 32K`: **`3,128`**; matches Pyroclast 16K `3,155` on same PC) |
| **Cold Model Load (52+ GB GGUF, Windows 11)** | `66–82 s` *(paged)* | **`28.5 s`** | **`-60.9%`** via Direct-IO (`FILE_FLAG_NO_BUFFERING`) |
| **Live 4-Subagent OpenCode E2E (116 SSE Turns, 0 Errors)** | — | **`159.6 agg`** B=4 full-run (**`183.8`** `<80K`), **`139.8`** B=3, **`113.6`** B=2, **`84.4`** B=1 MTP | Reached **`410K`** single-slot / **`>1.1M`** combined live KV (`91.0 tok/s` solo MTP @ `405K`, `1,709 tok/s` mean / `828K` tok GPU prefill); `45/45` `nc_unit_test` + `VERIFY-BATCH-SPEC` PASS |

---

## Meta Muse-Glimmer 1.5 30B (`strata-glimmer`, `v0.2.38` + `gfx1100` Phases G1–G4)

Native zero-rocBLAS Wave32 WMMA + Batched/Stochastic DFlash-2 + GPU Vision engine (`engine/src/glimmer/`), running **100% VRAM-resident** on RX 7900 XTX (`24 GiB` GDDR6, `960 GB/s` theoretical bandwidth) up to **512K context** with zero WDDM spill. See **[docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md](docs/GLIMMER_GFX1100_OPTIMIZATION_NOTES.md)** for the cross-engine engineering transfer analysis from NemoChonk, Qwen4, and Pyroclast.

### `gfx1100` HIP Enhancements Over Upstream `v0.2.38`
- **Windows RDNA3 Prefill Chunk Fix & Phase G2 Prefill Kernels (`glimmer_planner.hpp`, `glimmer_hip_wmma.cuh`, `glimmer_hip_flash_attn.cuh`):** Fixed `kCandidates` omitting `512` (`256 -> 512` default = `+36.6%` @ 32K) plus `GLIMMER_WDDM_CHUNK_CAP=2048` (`+57.1%` @ 32K, **`1,384 tok/s`** @ 2K, 0 WDDM TDR resets), `BK=32` 128×128 prefill WMMA (`GLIMMER_DENSE_BK=32`), and `exp2f` W16 FlashAttention (`GLIMMER_PREFILL_FA_W16=1`, **`-175 s`** at 490K prefill).
- **512K Paged KV, Wave32 WMMA Split-KV GQA-16 & Batched DFlash-2 (`GLIMMER_ATTN_WMMA_SPLIT=2`, `GLIMMER_PAGED_WMMA_SPLIT=2`, `GLIMMER_BATCH_DRAFT=2`, `GLIMMER_SHARED_PAGE_ATTN=1`):** Vectorized `q4_1`/`q8_0`/`nvfp4` paged KV + Wave32 FP16 WMMA Split-KV (`+62.4%` @ 32K, `+57.0%` @ 64K, `16/16` bit-exact), cross-slot shared-page Split-KV (`490K B=4`: `65.1 -> 83.8 tok/s`), and automatic unshared/B=1 split routing (`48K divergent B=4`: `+30.9%` to `152.3 agg tok/s`).
- **Phase G1 Prefix Reuse & Interleaved Prefill (`GLIMMER_INTERLEAVE_PREFILL=1`, `BYIELD`/`BSTOP` sync fix):** Retained-slot (Case A) and Radix+host SWA/DFlash snapshot (Case B) prefix reuse (`16K` TTFT `13.8 s -> 0.33 s` / `31.5 ms` solo; `128K` Turn-2 `41.9 ms`, `3,179×` faster; `137.4K` live E2E `99.999%` KV reuse) plus interleaved 1K-chunk prefill (`13.5×` lower worst-case batch stall) and slot-0-only multimodal cleanup preserving sibling slots `1..3`.
- **Phase G3 Decode Fusions & Zero-D2H GPU Sampler (`GLIMMER_FUSE_REDUCE_Q8=1`, `GLIMMER_FUSE_Q_GATE=1`, `GLIMMER_GPU_SAMPLE=1`, `GLIMMER_WMMA_SPLITK_WO=1`):** Fused split-reduce → `Q8_1` epilogue (0-ULP exact), Q+Gate pair-grid WMMA, `wo` Split-K, and zero-D2H batched GPU sampler (`B=4` official `T=1.0` `+56.7%`, `B=8` `+135.6%`).
- **Phase G3.5 Direct-on-Load `IQ3_S` Repack & D3DKMT WDDM Guard (`GLIMMER_KV_POOL_CAP_TOKS=557056`):** Streams all 222 `IQ3_S -> RP_Q4_IQ3S` repacks through one reusable staging buffer on load (`0` `hipFree` churn, **`-3.5 GiB`** WDDM heap retention) paired with a live D3DKMT adapter VRAM guard keeping 512K B4 under `24.0 GiB` committed GDDR6.
- **Phase G4 Lossless Stochastic Leviathan DFlash-2, 2-Stage Split-Top64 & Zero-Sync Solo (`GLIMMER_DFLASH_STOCHASTIC=1`, `GLIMMER_DFLASH_TEMP_SCALE=1.0`, `GLIMMER_VERIFY_SPLIT=1`, `GLIMMER_SOLO_ZERO_SYNC=1`):** Replaces one-hot argmax drafting with exact lossless stochastic candidate sampling (`1 - TV(p,q)` acceptance, verified across 9,000 GPU Monte Carlo trials, `max_p_err=0.0043`), 2-stage Split-Top64 verification (bit-exact at `V=202,048`), zero-sync solo draft→target handoff, and `--parallel 4` solo `GEN` paged reuse + Split-KV (**`+19.5%`** code `100.9 -> 120.6`, **`+26.5%`** edit `239.5 -> 303.1`, **`1.46×`** `--parallel 4` solo code `80.7 -> 117.9`, **`1.91×`** 16K solo `34.2 -> 65.2 tok/s`).
- **Zero-rocBLAS HIP GPU Vision V3 (`--vision-mode gpu`, `GLIMMER_VISION_STREAM=1`):** Wave32 BF16 WMMA GEMM, 16-key LDS online-softmax ViT attention (`attn_err=5.96e-08`), single-layer streaming weight buffer (`0` permanent VRAM / `0` WDDM spill), precomputed 2D RoPE, and 12-thread dequant/GELU/LN — **`512.5 s -> 11.03 s` cold (`46.5×` vs CPU), `1.14–3.67 s` warm**, plus `GLIMMER_VISION_STREAM=1` honors GPU streaming even under `--vision-mode auto`.

### Building `strata-glimmer` on Windows (ROCm 7.2 / HIP `gfx1100`)

```powershell
cmake -S engine/src/glimmer -B build-glimmer-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100

cmake --build build-glimmer-gfx1100 --target strata-glimmer glimmer_hip_tests glimmer_suffix_test
.\build-glimmer-gfx1100\glimmer_hip_tests.exe   # 16/16 PASS
.\build-glimmer-gfx1100\glimmer_suffix_test.exe # ALL PASSED
```

### Recommended RX 7900 XTX Production Configs (Port `8093`, LAN `0.0.0.0:8093`, Official `T=1.0, top_p=0.95, top_k=64`)

1. **ISTA `GSQ-RCO-IQ3_S` Batch-4 512K (default multi-agent profile):**
   - **CLI args:** `--model <path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf> --draft <path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf> --mmproj <path/to/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf> --vision-mode gpu --ctx 524288 --parallel 4 --kv q4_1 --kv-swa q8_0 --suffix 1`
   - **Server settings:** `"host": "0.0.0.0"`, `"port": 8093`, `"drafting": "dflash2"`, `"reasoning_effort": "high"`, `"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}`, `"tool_name_case": "fold"`, `"shell_loop_feedback": true`, `"opencode_idle_guard": true`.
   - **Footprint:** `17.01 GiB` engine bytes (`19.5 GiB` adapter dedicated / `22.5 GiB` committed idle, `23.8 GiB` post-vision, `< 24.0 GiB`).

   **Champion Batch-4 `env` flags:**
   ```json
   {
     "GLIMMER_WDDM_CHUNK_CAP": "2048",
     "GLIMMER_PREFILL_CHUNK": "1024",
     "GLIMMER_INTERLEAVE_PREFILL": "1",
     "GLIMMER_DENSE_BK": "32",
     "GLIMMER_PREFILL_FA_W16": "1",
     "GLIMMER_SHARED_PAGE_ATTN": "1",
     "GLIMMER_FUSE_REDUCE_Q8": "1",
     "GLIMMER_FUSE_Q_GATE": "1",
     "GLIMMER_FUSE_FFN_WMMA": "0",
     "GLIMMER_WMMA_SLC": "0",
     "GLIMMER_ATTN_WMMA_SPLIT": "2",
     "GLIMMER_PAGED_WMMA_SPLIT": "2",
     "GLIMMER_KV_SPLITS_T16": "64",
     "GLIMMER_WMMA_SPLITK_WO": "1",
     "GLIMMER_GPU_SAMPLE": "1",
     "GLIMMER_BATCH_SYNC_CONSOLIDATE": "1",
     "GLIMMER_BATCH_DRAFT": "2",
     "GLIMMER_KV_POOL_CAP_TOKS": "557056",
     "GLIMMER_SUFFIX_MIN_DFLASH": "16",
     "GLIMMER_DFLASH_STOCHASTIC": "1",
     "GLIMMER_DFLASH_TEMP_SCALE": "1.0",
     "GLIMMER_VERIFY_SPLIT": "1",
     "GLIMMER_SOLO_ZERO_SYNC": "1",
     "GLIMMER_VISION_STREAM": "1"
   }
   ```

2. **ISTA `GSQ-RCO-IQ3_S` Solo 512K:**
   - Same model/draft/mmproj/sampling/LAN settings with `--ctx 524288 --parallel 1 --kv q4_1 --kv-swa q8_0 --vision-mode gpu --suffix 1` and the solo Phase G2–G4 `env` flags (`WDDM_CHUNK_CAP=2048`, `PREFILL_CHUNK=1024`, `DENSE_BK=32`, `PREFILL_FA_W16=1`, `ATTN_WMMA_SPLIT=2`, `WMMA_SPLITK_WO=1`, `GPU_SAMPLE=1`, `FUSE_REDUCE_Q8=1`, `FUSE_Q_GATE=1`, `SUFFIX_MIN_DFLASH=16`, `DFLASH_STOCHASTIC=1`, `DFLASH_TEMP_SCALE=1.0`, `VERIFY_SPLIT=1`, `SOLO_ZERO_SYNC=1`, `VISION_STREAM=1`).

3. **Unbound `IQ4_XS` Solo 512K:**
   - **CLI args:** `--model <path/to/Muse-Glimmer-1.5-30B-Unbound-IQ4_XS.gguf> --draft <path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf> --mmproj <path/to/mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf> --vision-mode gpu --ctx 524288 --parallel 1 --kv q4_1 --kv-swa q8_0 --suffix 1` (same solo Phase G2–G4 `env` flags + `"aliases": ["glimmer-1.5-30b-iq3_s", "glimmer-1.5-30b-unbound"]`).
   - **Footprint & speed:** `17.87 GiB` engine bytes (`20.91 GiB` ded / `21.41 GiB` comm idle, `21.90–21.99 GiB` post-vision, `> 2.0 GiB` below 24 GiB), **`18.8 s`** load, **`84.2` code / `80.9` prose / `112.6` warmup tok/s** at `T=1.0`, **`11.42 s`** cold / **`3.67 s`** cached GPU BF16 vision.

### Verified RX 7900 XTX Benchmarks (2026-12-22, `ISTA GSQ-RCO-IQ3_S` + `Unbound IQ4_XS`, Official `T=1.0, p=0.95, k=64`)

| Benchmark (RX 7900 XTX, `512K q4_1/q8_0` unless noted) | Prior / Baseline | **Phase G4 Final (`f5f47bd8c`)** | Gain / Notes |
|---|---:|---:|---|
| **Solo Prefill (`pp512 / pp2048 / pp8192 / pp32768`, 128K)** | `982 / 947 / 901 / 755` *(cap 256)* | **`1,215 / 1,384 / 1,346 / 1,186`** *(peak `1,206`)* | **`+46%` to `+57%`** |
| **Solo Long-Context Prefill (`16K / 64K / 128K`, 512K)** | `13.8 s / 65.5 s / —` | **`1,327 / 1,078 / 961 tok/s`** (`12.4 / 60.3 / 133.2 s`) | Warm Turn-2 TTFT: **`31.5 ms`** (16K) / **`41.9 ms`** (128K) |
| **Solo `B=1` Official `T=1.0` (Code / Prose / Edit / 16K)** | `100.9 / 63.9 / 239.5 / 61.7` *(G3.5)* | **`120.6 / 72.9 / 303.1 / 65.0 tok/s`** | **`+19.5%` / `+14.0%` / `+26.5%` / `+5.4%`** (ABBA) |
| **`--parallel 4` Solo `GEN` `T=1.0` (Code / 16K / 128K)** | `80.7 / 34.2 / —` *(G3.5)* | **`117.9 / 65.2` *(88.2 T2)* `/ 45.5` *(98.1 T2)* `tok/s`** | **`1.46×`** code · **`1.91×`** 16K cold · **`3,179×`** 128K T2 TTFT |
| **`B=4` Continuous Batch `T=1.0` (64K Shared / 48K Div / 490K)** | `152.4 / 117.3 / 65.1 agg` | **`197.5 / 152.3 / 83.8 agg tok/s`** | **`+29.6%` / `+29.8%` / `+28.7%`** · 0 WDDM spill (`22.5 GiB` comm) |
| **Live 4-Subagent T3 Code E2E (58 Turns, `60,033` tok, `0` Err)** | `32.0` *(G1–G3)* / `25.2` *(G3.5)* E2E | **`78.6 E2E tok/s`** (`12.73 m`), **`40.6` med**, **`148.6` peak** | **`3.12×`** vs G3.5 · **`57.1 tok/s`** solo @ **`137.4K`** (`99.999%` reuse, `0.0 MiB` VRAM drift) |
| **GPU Vision V3 (`mmproj Q8_0`, 1080p PNG, Cold / Warm)** | `512.5 s` *(CPU)* / `1.16 s` | **`11.03 s` / `1.14 s`** *(17.3 s incl. 293-tok reply)* | **`46.5×`** vs CPU · `0 MiB` permanent VRAM |
| **Unbound `IQ4_XS` Solo 512K (`DFlash Q4_K`, `T=1.0`)** | `64.1 tok/s` *(128K pre-G4)* | **`84.2` code / `80.9` prose / `11.4 s` BF16 GPU vision** | `18.8 s` load · `21.4–21.9 GiB` committed VRAM (`< 24 GiB`) |

---

## Syncing With Upstream

```bash
git fetch upstream
git checkout main && git merge --ff-only upstream/main
git checkout q4-turbo-gfx1100 && git rebase main
```
