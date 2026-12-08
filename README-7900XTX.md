# Strata-7900XTX (`q4-turbo-gfx1100`)

RX 7900 XTX (`gfx1100` / RDNA3 Wave32) optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), focused on **Qwen4-35B-A3B (`q4_lite`)** with 256K elastic INT8 KV context, MTP (`1207`) + coupled Gumbel / DFlash-2 speculative decoding, SSD conversation streaming, and custom ROCm/HIP Wave32 kernels.

## Branch Layout

- `q4-turbo-gfx1100` *(default)* — RX 7900 XTX (`gfx1100`) kernel, serve, and SSD-swap stack (rebased on upstream `0.1.76`).
- `main` — Clean mirror of `upstream/main` (`Niko1221/Strata`) for rebasing and upstream syncs.

## Key Additions Over `upstream/main`

All fork optimizations are strictly **opt-in via environment variables or CLI flags**; leaving them unset preserves upstream behavior.

### Decode Kernels (`gfx1100` / RDNA3 Wave32)
- **Wave32 GDN `a/b` & `BV=8` Recurrence (`STRATA_GDN_AB_HIP=1`, `STRATA_GDN_BV8=2`)** (`engine/src/kernels/cuda/verify_kernels.cu`) — 4-warp/row vectorized GDN `a/b` projection (`2.0×` faster @ `T=4`, `4.1×` @ `T=8`) plus 512-CTA single-wave `BV=8` GDN recurrence with 0 `__syncthreads()` and 128-thread output norm (`-17%` @ `T=4`, `-27%` @ `T=8`, 0-ULP bit-exact).
- **Low-VGPR HC `Q8_0` Down & LDS-Fused `tsum<P>` HC Up (`STRATA_GR_DOWN_HIP=2`, `STRATA_GR_UP_HIP=3`)** (`engine/src/kernels/cuda/fused_gr.cu`) — Loads `w_norm` once per thread instead of `T` copies, eliminating `540 B/thread` private scratch spill in `hc_down` (`-91 µs @ T4`, `-294 µs @ T8`), paired with 512-thread LDS-fused `hc_up` auto-selected for `T<=2 || T>=5` (`128/128` bit-exact).
- **Vectorized 4-Wave Router (`STRATA_ROUTER_HIP=1`)** (`engine/src/kernels/cuda/native_bf16.cu`) — `uint4` BF16 weight + `float4` FP32 activation GEMV for the MoE router + shared gate (`-77 µs @ T4`, `-108 µs @ T8`).
- **8-Lane Sub-Warp `IQ3_S` Expert Down (`STRATA_EXPERT_GFX11=3`)** (`engine/src/kernels/cuda/iq_kernels.cu`) — Unlocks 8-lane sub-warp `IQ3_S` down projection in `native_down_lds_kernel` (`-93 µs @ T4`, `-255 µs @ T8`).
- **Opt-In `Q4_0` LM Head + Zero-LDS Wave32 DPP `Q4_0` GEMV (`STRATA_HEAD_Q4=1`)** (`engine/src/core/native_head.cpp`, `engine/src/kernels/cuda/rdna_mmvq.cu`, `engine/src/kernels/cuda/native_mmvq.cu`) — Multithreaded load-time `Q6_K → Q4_0` LM head quantization (`397.9 → 272.8 MiB`, `+125 MiB` VRAM saved; draft head `64.9 → 44.5 MiB`) served by a 1-Wave32/row zero-LDS DPP kernel (`head -164 µs @ T4`, `-124 µs @ T8`; passes full `7/7` quality gate). Set `STRATA_HEAD_Q4=0` for the lossless `Q6_K` head.
- **Fused MTP Greedy Pick & Async Verify Sampling (`STRATA_MTP_FUSE_PICK_HIP=1`, `STRATA_MULTI_BLOCK_ARGMAX=1`, `STRATA_VERIFY_ASYNC_SAMPLE=1`)** (`engine/src/core/mtp.cpp`, `engine/src/core/verify.cpp`, `engine/src/kernels/cuda/verify_kernels.cu`) — Cuts MTP overhead (`2.664 → 2.516 ms/round`) and enqueues `sample_tokens` before stream sync on sampled verify windows.
- **Wave32 Attention, Top-K & DFlash-2 Support** — Unlocks `STRATA_ATTN_V3=1`, `STRATA_QSA_SPLIT_ATTN=1`, `STRATA_SELECT_LONG=1`, coupled DFlash-2 (`STRATA_DF2_COUPLED=1`, `STRATA_DF2_COUPLED_MIN_P=0.30`, `STRATA_DF2_GEMM_WMMA=1`, `STRATA_DF2_KV_F16=1`), and `STRATA_SERVE_OWN_BUFFERS=1`.

### Prefill & VRAM (`gfx1100`)
- **Fused Prefill GDN Kernel (`STRATA_GDN_FUSE=1`, `STRATA_GDN_CHUNKED=2`)** (`engine/src/prefill/kernels.cu`) — Fuses prefill GDN chunk ops alongside RDNA3 WMMA prefill (`STRATA_HIP_WMMA=1`, `STRATA_PA_FAST=1`, `STRATA_SELECT_WMMA=1`, `STRATA_SELECT_F16=1`, `STRATA_PF_F16=2`, `STRATA_PF_DM16=1`, `STRATA_PF_HCDOWN=1`, `STRATA_PF_FUSED=1`).
- **26-Shape `q4_lite` hipBLASLt Tuning Table** ([terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt](terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt)) — Custom `gfx1100` ROCm `100500` tuning table covering all `q4_lite` GEMM shapes (`N=2048`, `FF=512`, `C=8192`).
- **Elastic KV With Full Expert Residency (`--kv-grow`, `STRATA_KV_GROW_FLOOR=10240`)** — Starts at `16K` KV cells (`0.21 GiB`) and grows smoothly to `256K` (`2.84 GiB`) with `0` expert evictions (`10,240/10,240` experts remain 100% VRAM-resident even past `221K` context).

### Serve & Context Management
- **SSD Conversation Tier Streaming (`STRATA_SPILL_STREAM=1`)** — Streams conversations that do not fit the RAM cache directly to the SSD tier without a host copy and reloads cleanly when RAM headroom is made.
- **Wide Prompt Lookup & Suffix Indexing (`--lookup-max-t 16 --lookup-sizes 10,12,16`, `STRATA_SUFFIX_V2=1`, `STRATA_SUFFIX_SHADOW=1`)** — Unlocks `10/12/16`-token zero-draft-cost verify windows and BPE-boundary shadow matching for agentic code edits and tool-call JSON.
- **Upstream PR Integrations** — Includes `#8562`, `#8563`, `#8469`, `#8603`, `#8480`, `#8570`, `#8683`, `#8610`, `#8628`, `#7858`, `#8604`, plus RDNA3/HIP PRs `#7353`, `#7842`, `#7896`, `#8346`, `#8430`, `#8432`, `#8433`, `#8528`.

## Building on Windows (ROCm / HIP `gfx1100`)

```powershell
cmake -S engine -B build-q4lite-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 `
  -DSTRATA_GEOMETRY=q4_lite

cmake --build build-q4lite-gfx1100 --target strata
```

## Recommended RX 7900 XTX Configuration (`Qwen4-35B-A3B` IQ3_S + MTP `1207`)

**Key CLI args:** `--kv int8 --kv-grow --max-context 262144 --prefill 4096 --spec 8 --lookup-max-t 16 --lookup-sizes 10,12,16` (with `"qwen4_mtp": "<path/to/mtp-rt-1207>"`).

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
  "STRATA_PF_HCDOWN": "1",
  "STRATA_PF_FUSED": "1",
  "STRATA_MTP_DRAFT_VOCAB": "<path/to/draft_vocab_en.bin>",
  "STRATA_ATTN_V3": "1",
  "STRATA_QSA_SPLIT_ATTN": "1",
  "STRATA_SELECT_LONG": "1",
  "STRATA_SELECT_LONG_AT": "16384",
  "STRATA_FUSE_CONVAB": "0",
  "STRATA_SPEC_COST": "1",
  "STRATA_SPEC_MIN_P": "0.0",
  "STRATA_SPEC_COUPLED": "1",
  "STRATA_SPEC_GUMBEL": "1",
  "STRATA_MTP_HIP_PRIO": "1",
  "STRATA_KV_GROW_FLOOR": "10240",
  "STRATA_HIPBLASLT_TUNING": "<path/to/terminal/tools/hip/gfx1100-q4lite-hipblaslt-100500.txt>",
  "STRATA_GDN_CHUNKED": "2",
  "STRATA_GDN_FUSE": "1",
  "STRATA_HIP_WMMA": "1",
  "STRATA_PA_FAST": "1",
  "STRATA_SELECT_WMMA": "1",
  "STRATA_SELECT_F16": "1",
  "STRATA_MMVF_ROWS": "0",
  "STRATA_GDN_AB_HIP": "1",
  "STRATA_GDN_BV8": "2",
  "STRATA_GDN_SPLIT": "8",
  "STRATA_Q6_PACKED": "0",
  "STRATA_HC_Q8": "1",
  "STRATA_GR_DOWN_RPW": "1",
  "STRATA_GR_Q32_G": "1",
  "STRATA_GR_DOWN_HIP": "2",
  "STRATA_GR_UP_HIP": "3",
  "STRATA_EXPERT_GFX11": "3",
  "STRATA_ROUTER_HIP": "1",
  "STRATA_MTP_FUSE_PICK_HIP": "1",
  "STRATA_MULTI_BLOCK_ARGMAX": "1",
  "STRATA_VERIFY_ASYNC_SAMPLE": "1",
  "STRATA_SUFFIX_V2": "1",
  "STRATA_SUFFIX_SHADOW": "1",
  "STRATA_HEAD_Q4": "1"
}
```

> Set `"STRATA_HEAD_Q4": "0"` to keep the lossless `Q6_K` LM head (uses `+125 MiB` more VRAM; both `Q6_K` and `Q4_0` pass the `7/7` quality gate).

## Benchmarks (RX 7900 XTX · Qwen4-35B-A3B IQ3_S · 256K INT8 KV)

Measured on an **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM, Windows / TheRock ROCm 10.2 / Clang 24)** running `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`10,240/10,240` experts VRAM-resident) with the `1207` MTP drafter. Sampled `<think>` reasoning is reported separately from greedy (`temp=0`) and verbatim file-rewrite benchmarks.

### 1. Same-Hardware Progression (`0.1.76` Baseline → Wave 1–7 + Tier 1)

| Metric | `0.1.76` Baseline (MTP `1207`) | Wave 7 (`Q6_K` Head) | Wave 7 + Tier 1 (`Q4_0` Head) | Gain vs Baseline |
|---|---:|---:|---:|---:|
| **Prefill 16K** | 5,555 tok/s | 7,078 tok/s | **7,275 tok/s** *(peak 7,320)* | **+31.0%** *(+31.8%)* |
| **Prefill 62K** | 5,342 tok/s | 6,736 tok/s | **6,988 tok/s** | **+30.8%** |
| **Code Greedy (`temp=0`, 400 tok)** | 266.9 tok/s | 312.4 tok/s | **335.1 tok/s** *(10.66 ms/w)* | **+25.6%** |
| **Think4 Suite (`temp=0.6–0.7`, 4 prompts)** | 212.0 tok/s | 219.7 tok/s | **222.0 tok/s** *(10.72 ms/w)* | **+4.7%** |
| **All 5 Prompts Weighted** | 216.4 tok/s | 226.4 tok/s | **229.8 tok/s** | **+6.2%** |
| **44K Agent File Rewrite (`temp=0`, 600 tok)** | — | 421.1 tok/s | **472.2 tok/s** *(99.0% sfx acc)* | **+12.1% vs W7** |
| **Profiled Verify GPU (`T=1 / T=4 / T=8`)** | 8.99 / 9.77 / 13.44 ms | 6.85 / 8.68 / 11.09 ms | **6.62 / 8.45 / 10.86 ms** | **-26% / -14% / -19%** |
| **7-Check Quality Gate** | 7/7 | **7/7** | **7/7** | Pass |

*Quality gate checks: `math_yield`, `math_mod`, `code_intervals`, `code_rpn`, `strict_json`, `needle_16k`, `vision_ocr`.*

### 2. Real-World Long-Context Agent Sessions (`96K → 215K` Live Workload)

Head-to-head comparison of two same-day real coding-agent sessions from `qwen4-iq3s-256k-ssdswap.engine.log`:

| Context Bucket / Metric | Previous Engine + DFlash-2 (1,023 reqs) | New Wave 7 + MTP `1207` (52 reqs) | Delta |
|---|---:|---:|---:|
| **Decode `96K–160K`** (weighted / median) | 206.7 / 201.8 tok/s *(12.72 ms/w)* | **225.4 / 231.6 tok/s** *(11.98 ms/w)* | **+9.0% / +14.8%** |
| **Decode `160K–256K`** (weighted / median / p90) | 196.3 / 192.6 / 235.7 tok/s *(2.55 t/w)* | **240.2 / 269.8 / 345.5 tok/s** *(3.21 t/w)* | **+22.4% / +40.1% / +46.6%** |
| **Overall Weighted / Median Decode** | 207.0 / 198.9 tok/s *(84K avg ctx)* | **233.6 / 251.1 tok/s** *(170K avg ctx)* | **+12.8% / +26.2%** |
| **Overall Prefill (`>1K` / `64K+`)** | 4,400 *(5,351 / 5,709)* tok/s | **5,796 *(6,363 / 6,559)* tok/s** | **+31.7% *(+18.9% / +14.9%)*** |
| **Peak Turn / Long-Turn Decode** | — | **414.0 tok/s** @ 183K · **316.8 tok/s** @ 211K (1.7K gen) | 0 evictions @ 221K KV |

### 3. Apples-to-Apples Engine Comparison (Prior `0.1.75.2` + DFlash-2 Suite, Greedy `temp=0`, 400 tok)

| Engine | Prose | Code | Arith (greedy)* | Mean Decode | Cold Prefill (~3–4K) | Cold Prefill (~12–13K) |
|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp` ROCm (no spec) | 95.8 | 96.5 | — | 96.2 t/s | — | — |
| `llama.cpp` ROCm (`DFlash-2 n=3`) | 96.2 | 135.1 | 185.4 | 138.9 t/s | 2,742 t/s | 3,028 t/s |
| `llama.cpp` Vulkan (`DFlash-2 n=3`, Q8 256K) | 106.8 | 146.5 | 201.6 | 151.6 t/s | 2,488 t/s | 2,603 t/s |
| Stock Strata (`0.1.75.2` IQ3_S baseline) | 159.3 | 186.5 | 191.7 | 179.2 t/s | 2,262 t/s | 2,560 t/s |
| **Strata-7900XTX (`0.1.75.2` DFlash-2)** | **171.4** | **246.9** | **369.1** | **262.4 t/s** | **5,751 t/s** | **6,109 t/s** |

### 4. Third-Party Evaluation Scorecard (Prior `0.1.75.2` DFlash-2 Run)

| Benchmark | Split / Setup | Score | Mean Decode | Notes |
|---|---|---:|---:|---|
| **OpenAI HumanEval** | 20 stratified (`0..152`), `low` (`budget=768`, `temp=0.2`) | **20/20 (100.0%)** | 397.0 t/s* | Suffix-match drafting on prompt docstrings |
| **OpenAI GSM8K** | First 25 test problems, `low` (`budget=1024`, `temp=0.6`) | **24/25 (96.0%)** | 332.8 t/s* | Short structured math (`avg 46` think tok) |
| **AllenAI ARC-Challenge** | First 30 test problems, `off` (direct 1-letter MCQ) | **29/30 (96.7%)** | 127.1 t/s | 1–2 token replies |
| **NIAH (1.4K–170K)** | 7 depths, exact archival code recall | **7/7 (100.0%)** | 209.1 t/s | Zero retrieval drops out to 170K tokens |
| **OpenAI Tool Calling** | 5 multi-tool schema/argument checks (`off`, `temp=0.0`) | **5/5 (100.0%)** | 176.5 t/s | Exact function name & typed JSON arguments |

## Syncing With Upstream

```bash
git fetch upstream
git checkout main && git merge --ff-only upstream/main
git checkout q4-turbo-gfx1100 && git rebase main
```
