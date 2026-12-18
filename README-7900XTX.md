# Strata-7900XTX (`q4-turbo-gfx1100`)

RX 7900 XTX (`gfx1100` / RDNA3 Wave32) optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), focused on **100% lossless 5-slot Qwen4-35B-A3B (`q4_lite`, Pure `Q6_K` Head)** with 256K elastic INT8 KV context (`16,384` GPU-resident KV tokens, `10,240/10,240` experts VRAM-resident with zero evictions and zero prefill expert-cache borrowing), layer-major coalesced multi-slot prefill (`STRATA_LM_HIP`, `STRATA_COALESCE_PREFILL=5`), slim batch slots + in-slot follow-up reads (`STRATA_SLOT_SLIM=1`, `STRATA_KV_SHORT_FAST=1`, `STRATA_SLOT_READ=1`), MTP `1207` + step-by-step early stop (`STRATA_MTP_EARLY_STOP=1`, exact `STRATA_SPEC_PROB_GATE=top`) + coupled Gumbel / suffix-v3 speculative decoding, SSD conversation streaming with `WindowsSegmentPoolOs`, opt-in agent loop guards, and custom ROCm/HIP Wave32 kernels.

## Branch Layout

- `q4-turbo-gfx1100` *(default)* — RX 7900 XTX (`gfx1100`) Wave 1–12 kernel stack, 5-slot HIP batching + layer-major coalesced prefill + in-slot reads, PR `#8894` Wave32 verify-window kernels, Waves A–D selective upstream integrations (including opt-in Wave32 cooperative GDN/HC, QSA-sparse MTP, 64-CTA top-4, 128K SAM, slim batch slots, and KV-short fast path), opt-in AVX-512 CPU offload paths, opt-in shell/OpenCode loop guards, and SSD-swap stack.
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
- **5-Slot HIP Batched Decode, In-Slot Follow-Up Reads & Wide T=9..16 Kernels (`STRATA_BATCH_QSA_STREAM_OPT=1`, `STRATA_BATCH_HIP_GROUPS=1`, `STRATA_BATCH_SHARE_ROPE=1`, `STRATA_SLOT_SLIM=1`, `STRATA_KV_SHORT_FAST=1`, `STRATA_SLOT_READ=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_MTP_FUSED=1`, `STRATA_BATCH_ASYNC_COMMIT=1`, `STRATA_BATCH_MTP_DYNAMIC=2`, `STRATA_BATCH_MTP_SFX=1`, `STRATA_ROUTER_HIP_WIDE=1`, `STRATA_QSA_ATTN_BATCH64=1`, `STRATA_ATTN_MERGE_V2=1`, `STRATA_ATTN_V3_SLOTS=1`, `STRATA_PAIR2_WIDE_HIP=1`, `STRATA_RDNA_Q80_PAIR_WIDE=1`, `STRATA_GR_WIDE_HIP=2`)** — Eliminates RDNA3 `T=9..16` batched decode cliffs with opt-in wide HIP kernels, slim slot sessions (`-360.2 MiB` across 5 slots), in-slot follow-up reads (`0.3 ms` setup without pausing active slots), batch layer-commit, MTP pick skip, dynamic multi-draft, and batch suffix.
- **Layer-Major Coalesced Prefill & LCP Prefix Sharing (`STRATA_LM_HIP=1`, `STRATA_COALESCE_LCP=1`, `STRATA_PREFILL_LM_TOKENS=80000`, `STRATA_COALESCE_PREFILL=5`, `STRATA_COALESCE_TOKENS=524288`, `STRATA_COALESCE_DELTA_BUDGET=1`, `STRATA_COALESCE_MIN_REQS=2`, `STRATA_COALESCE_BURST_MS=500`, `STRATA_COALESCE_WAIT_MS=150`, `STRATA_COALESCE_SOLO_WAIT_MS=100`)** — Ports `Prefill::run_multi` to HIP with Windows WDDM headroom (`960 MiB` super-chunk floor), KV prefetch, warm follower-slot LCP preservation, and delta-budget coalescing (`28,023 tok/s` effective prefill on `5×16K` shared agent prompts).
- **Windows Segment Pool & Direct KV DMA (`STRATA_PARK_SEGPOOL_MIB=2048`, `STRATA_PARK_ASYNC=0`, `STRATA_KV_HOST_DMA=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_ARENA_PIN_GIB=none`)** — `WindowsSegmentPoolOs` backing for parked conversation segments plus host-DMA KV transfers and compacted PLE copies.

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
`--kv int8 --kv-resident 16384 --max-context 262144 --prefill 16384 --vram-reserve-mib 1024 --spec 8 --spec-min-p 0.5 --lookup-max-t 16 --lookup-sizes 10,12,16 --conversation-cache-mib 16384 --conversation-cache-min-free-mib 8192 --ssd-experts --vision`
(using the original `Qwen4-35B-A3B` `IQ3_S` weights with shared `IQ4_NL` PLE table, `"qwen4_mtp": "<path/to/mtp-rt-1207>"`, `"qwen4_mtp_mode": "auto"`, `"qwen4_mtp_spec": 8`, and elastic CPU vision).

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
  "STRATA_MTP_DRAFT_VOCAB": "<path/to/draft_vocab_en.bin>",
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
  "STRATA_PREFILL_LM_TOKENS": "80000",
  "STRATA_COALESCE_PREFILL": "5",
  "STRATA_COALESCE_TOKENS": "524288",
  "STRATA_COALESCE_DELTA_BUDGET": "1",
  "STRATA_COALESCE_MIN_REQS": "2",
  "STRATA_COALESCE_BURST_MS": "500",
  "STRATA_COALESCE_WAIT_MS": "150",
  "STRATA_COALESCE_SOLO_WAIT_MS": "100",
  "STRATA_PARALLEL_STICKY_S": "120",
  "STRATA_PARK_SEGPOOL_MIB": "2048",
  "STRATA_PARK_ASYNC": "0",
  "STRATA_KV_HOST_DMA": "1"
}
```

> **Why 5 slots (`parallel: 5`) + `STRATA_SLOT_READ=1` + `STRATA_SPEC_PROB_GATE=top` is the RX 7900 XTX sweet spot:** With **Pure `Q6_K` LM Head (`STRATA_HEAD_Q4=0`)** and **`STRATA_SLOT_SLIM=1`** (`-360.2 MiB` saved across 5 slots), `--batch 5` keeps all `10,240/10,240` experts VRAM-resident (`12.22 GiB`), fits dedicated `STRATA_SERVE_OWN_BUFFERS=1` prefill buffers (`2.35 GiB of 3.74–3.85 GiB free: no loan`), and leaves **`1,239–1,277 MiB` VRAM free** (`~280–317 MiB` above `Prefill::run_multi`'s `960 MiB` Windows-HIP super-chunk guard). That unlocks **working `BCO` coalesced prefills** (`28,023 tok/s` effective on `5×16K` shared agent prompts; `4/7` real swarm co-reads succeeded vs `0/7` at `--batch 6`, where free VRAM hovered at `914–1,011 MiB` and every swarm co-read declined). Paired with **`STRATA_SLOT_READ=1`** (in-slot follow-up reads with `0.3 ms` setup instead of pausing active slots for serial copy-out/prefill/copy-in) and **`STRATA_SPEC_PROB_GATE=top`** (exact rejection-sampling target distribution in `--batch` mode), `--batch 5` beats `--batch 6` on real end-to-end swarm wall-clock throughput (**`320.9` vs `315.7 rows/s`**, **`74.2%` vs `68.5%` decode duty**) while delivering **+15% faster per-agent decode** (`~125` vs `~108 tok/s` short) and zero KV overflows. Moving to `--batch 8` (`4.37 GiB` slot sessions) drops below `STRATA_SERVE_OWN_BUFFERS=1`'s `need + 1 GiB` threshold and falls back to borrowing expert cache slots (`8.5K → 3.4K tok/s` prefill). Set `"STRATA_HEAD_Q4": "1"` only if you need an extra `+125 MiB` VRAM.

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

### 5. Multi-Slot Batch Scaling (`B4 / B5 / B6 / B8`), Live T3 Swarm E2E & Wave D Measurements

Measured on RX 7900 XTX (`gfx1100`, 24 GiB VRAM, Windows 11, HIP `q4_lite`, `Qwen4-35B-A3B` `IQ3_S` + Pure `Q6_K` head, `--kv int8 --kv-resident 16384 --prefill 16384`, MTP `1207`, `STRATA_SPEC_COST=1`):

| Concurrency / Arm | `BGEN-1` Short / 8K / 16.5K Decode | `BGEN-1` 8K / 16.5K Prefill | Full-Batch Short Decode (agg / slot) | Full-Batch Seq Prefill / Decode | Full-Batch `BCO` / `LCP` (pp / dec agg) | Prefill Buffers & Free VRAM |
|---|---:|---:|---:|---:|---:|---|
| **`--batch 4`** (`HEAD` default) | `243.0` / `234.4` / `226.6` | `8,840` / `8,434` | `485.8` (`138.0/s`) | `4×4K`: `8,153` / `499.6` | `4×4K`: BCO `7,881`/`504.8` · LCP `10,590`/`494.6` | Own buffers (`no loan`), `~2.20 GiB` free |
| **`--batch 5` (recommended)** (`SLIM` + `KV_SHORT` + `EARLY_STOP` + `SLOT_READ`) | **`244.5`** / **`231.8`** / **`227.5`** *(Solo `262.6` / `261.9`)* | **`9,094`** / **`8,703`** | **`587.8–593.2`** (**`125/s`**) | `5×3K`: `7,677` / `549.5` | `5×3K` BCO **`6,875`** (`4/4` OK) · `5×4K` LCP **`10,567`** · `5×16K` LCP **`28,023`**/`564.4` | **Own buffers (`no loan`), `1,239–1,277 MiB` free** |
| **`--batch 6`** (`HEAD` + `SLIM` + `KV_SHORT`) | `242.4` / `226.5` / `247.2` | `8,449` / `8,407` | `598.3–602.8` (`108/s`) | `6×4K`: `7,971–8,117` / `580.5` | `6×4K`: Seq fallback (`>16K`) · LCP `9,679`/`585.6` *(live swarm: `0/7` BCO)* | Own buffers (`no loan`), `914–1,055 MiB` free |
| **`--batch 8`** (`HEAD` + `SLIM` + `KV_SHORT`) | `264.7` / `245.1` / `215.8` | `3,355` / `3,378` *(-60%)* | `639.6` (`83.8/s`) | `8×4K`: `2,396` *(-70%)* / `626.0` | `8×4K`: BCO `6,163`/`635.5` · LCP `7,297`/`605.3` | **Borrows expert cache** during prefill |

**End-to-End Multi-Agent T3 Code Swarm Verification (`Qwen4-35B-A3B` IQ3_S, `T=0.6`, real OpenCode tool-calling codebase audits, 17K–193K contexts):**

| Live Swarm Metric | `--batch 6` (6 agents, `SLOT_READ=0`) | **`--batch 5` (5 agents, `SLOT_READ=1`)** | Delta |
|---|---:|---:|---:|
| **Agents completed cleanly** | 5 / 6 *(1 interrupted on `grep` loop)* | **5 / 5** *(0 loops, 0 cancels)* | **100% clean** |
| **Pure GPU batched decode** | `460.6 rows/s` (`17.91 ms/w`) | `432.6 rows/s` (**`15.38 ms/w`**, `-14.1%` ITL) | Faster per-slot |
| **Wall-clock batch throughput (incl. admissions)** | `315.7 rows/s` over `660.8 s` | **`320.9 rows/s`** over `399.2 s` *(main burst `326.7`)* | **+1.6% faster e2e** |
| **Batch decode duty cycle** | `68.5%` *(31.5% paused in admissions)* | **`74.2%`** *(25.8% paused; tail bursts `85.6%–94.0%`)* | **+5.7 pp GPU duty** |
| **Real new-token prefill rate** | `3,286.5 tok/s` (`133` small `<500` turns = `43.6 s`) | **`3,843.8 tok/s`** (`33` small `<500` turns = `12.1 s`) | **+17.0% faster** |
| **`BCO` coalesced prefills** | `0 / 7` *(all 7 declined: `914 < 978 MiB`)* | **`4 / 7`** *(`4/4` post-warmup at `1,128–1,134 MiB`)* | **Restored** |
| **`STRATA_SLOT_READ=1` in-slot turns** | `0` | **`26` turns** (`0.30 ms` median setup) | **Zero-pause reads** |
| **Batch MTP acceptance** | `80.3%` (`92,918 / 115,672`) | **`89.6%`** (`60,545 / 67,555`) | **+9.3 pp** |
| **Per-turn HTTP decode (`tok/s`)** | — | **median `88.0` · mean `95.2` · max `214.1`** (`128,662` tok) | Crisp latency |
| **KV `OVERFLOW` warnings** | `51` | **`0`** | **Zero overflow** |

- **Live Batch-5 HTTP Smoke (`T=0.6`, Vision + Loop Guards active):** `10,240/10,240` experts resident, `CUDA0 keeps its own prompt buffers (2.35 GiB of 3.74 GiB free): no loan`, `1,239 MiB` VRAM free; 5-way shared-system burst coalesced all 5 prompts in **209 ms** (`429.7 rows/s` wall-clock, **`99.8%` decode duty**); 5-way follow-up ran all 5 turns via `STRATA_SLOT_READ=1` (`0.0 ms` setup, **`97.9%` decode duty**).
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

## Syncing With Upstream

```bash
git fetch upstream
git checkout main && git merge --ff-only upstream/main
git checkout q4-turbo-gfx1100 && git rebase main
```
