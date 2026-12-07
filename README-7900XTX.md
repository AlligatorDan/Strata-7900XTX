# Strata-7900XTX (`q4-turbo-gfx1100`)

RX 7900 XTX (`gfx1100` / RDNA3 Wave32) optimized fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), focused on **Qwen4-35B-A3B (`q4_lite`)** with 256K context, DFlash-2 speculative decoding, SSD conversation streaming, and ROCm/HIP Wave32 kernels.

## Branch Layout

- `q4-turbo-gfx1100` *(default)* — RX 7900 XTX (`gfx1100`) kernel, serve, and SSD-swap stack.
- `main` — Clean mirror of `upstream/main` (`Niko1221/Strata`) for rebasing and upstream syncs.

## Key Additions Over `upstream/main`

### Decode, DFlash-2 & Attention (`gfx1100` / Wave32)
- **Coupled DFlash-2 sampling (`STRATA_DF2_COUPLED=1`, `STRATA_DF2_COUPLED_MIN_P=0.30`)** — Gumbel-max coupled candidate selection sharing `strata::core::gumbel_exp` with `sampler.cu` across solo serve, multi-slot `--batch` (`slot_df2`), and CLI; separate min-p gating for coupled sampled requests while keeping `--spec-min-p 0.5` for greedy code.
- **Wave32 INT8 QSA Attention (`STRATA_ATTN_V3=1`)** — Unlocks coalesced warp `attn_chunk_q8_v3_kernel` on Wave32 HIP (batched and single-query).
- **Multi-CTA Wave32 QSA Top-K (`STRATA_SELECT_LONG=1`, `STRATA_SELECT_LONG_AT=16384`)** — Multi-CTA block selection for long-context HIP decode.
- **FP16 WMMA DFlash-2 GEMM & Native FP16 KV Ring (`STRATA_DF2_GEMM_WMMA=1`, `STRATA_DF2_KV_F16=1`, `STRATA_DF2_HEAD_Q4`)** — WMMA draft GEMM and halved-bandwidth FP16 2K KV ring for `gfx1100`.
- **RDNA3 Wave32 IQ2/IQ3/IQ4_XS & Fused Kernels** — Wave32 dequant/MMVQ kernels (`native_h11p_kernel`, `native_mmvq_pair` / `native_mmvq_pair_diff`, `STRATA_QSA_ROWS=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_FUSE_CONVAB=1`, `STRATA_FUSE_DENSE_MMVQ=1`, `STRATA_Q8_INPLACE=1`), dead float32 store skip in `s26_swiglu_q8_1_kernel` (`#8603` + IQ3_S extension), and `STRATA_SERVE_OWN_BUFFERS=1` zero-borrow serve mode.

### Prefill & VRAM (`gfx1100`)
- **RDNA3 WMMA Prefill (`STRATA_PF_F16=2`, `STRATA_PF_DM16=1`, `STRATA_PF_HCDOWN=1`, `STRATA_PF_FUSED=1`)** — FP16 WMMA prefill path tuned for RX 7900 XTX.
- **Opt-in Prefill Head Alias with DFlash-2 (`#8480`)** — Allows `--prefill-head-alias` alongside `--draft dflash2 --draft-fallback none` (with `--short-read 0`) to free ~1.8 GiB VRAM when needed.

### Serve & Context Management
- **SSD Conversation Tier Streaming (`STRATA_SPILL_STREAM=1`)** — Streams conversations that do not fit the RAM cache directly to the SSD tier without a host copy and reloads them cleanly when RAM headroom is made.
- **Upstream PR Integrations** — Includes `#8562` (Qwen4 `</think>` budget wrap-up matching template for KV prefix reuse), `#8563` (tool-call argument order preservation), `#8469` (preserve engine drafting flags in `qwen4_family.py`), `#8603`, `#8480`, plus RDNA3/HIP PRs `#7353`, `#7842`, `#7896`, `#8346`, `#8430`, `#8432`, `#8433`, `#8528`.

## Building on Windows (ROCm / HIP `gfx1100`)

```powershell
cmake -S engine -B build-q4lite-gfx1100 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_HIP=ON `
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 `
  -DSTRATA_GEOMETRY=q4_lite

cmake --build build-q4lite-gfx1100 --target strata
```

## Recommended RX 7900 XTX Environment (`qwen4-35b-a3b` IQ3_S + DFlash-2)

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
  "STRATA_DRAFT": "dflash2",
  "STRATA_DRAFT_MODEL": "<path/to/qwen4-35b-a3b-dflash2.q4_0-selq4.pack>",
  "STRATA_DRAFT_FALLBACK": "none",
  "STRATA_DRAFT_TAP": "block-input",
  "STRATA_DRAFT_CAP": "8",
  "STRATA_DF2_HEAD_Q4": "0",
  "STRATA_DF2_LOG_MIB": "2048",
  "STRATA_DF2_COUPLED": "1",
  "STRATA_DF2_COUPLED_MIN_P": "0.30",
  "STRATA_ATTN_V3": "1",
  "STRATA_SELECT_LONG": "1",
  "STRATA_SELECT_LONG_AT": "16384",
  "STRATA_DF2_KV_F16": "1",
  "STRATA_FUSE_CONVAB": "1",
  "STRATA_DF2_GEMM_WMMA": "1"
}
```

> All fork optimizations above are opt-in via environment variables; leaving them unset keeps upstream behavior.

## Benchmarks (RX 7900 XTX · Qwen4-35B-A3B IQ3_S · 256K INT8 KV)

Measured on an RX 7900 XTX (`gfx1100`, 24 GiB VRAM) with `Qwen4-35B-A3B-GSQ-RCO-IQ3_S`, 256K INT8 KV cache, and the recommended DFlash-2 (`cap=8`, coupled `min_p=0.30`) environment above. **Real-world sampled `<think>` reasoning (`temp=1.0`)** is reported separately from **greedy (`temp=0`, `off`) / suffix-boosted** benchmarks so speculative acceptance inflation is never conflated with everyday thinking speed.

### 1. Real-World Sampled `<think>` Decode (`temp=1.0`, Coupled DFlash-2)

| Workload | Context | Sample Size | Median / Mean Decode | Notes |
|---|---:|---:|---:|---|
| Open-ended `<think>` (`think4` suite) | 54–78K | 4 prompts × 900 tok | **197.6 tok/s** | 2.34 tok/window, 33–45% draft acc |
| Live agentic sessions (`20K+` ctx) | 20K–205K | 236 turns (`≥200` tok) | **193.1** median / **194.3** mean | p10 `144.3` – p90 `254.2` tok/s |
| Live agentic sessions (`50K–150K`) | 50K–150K | 133 turns | **194.6** median / **196.8** mean | Sustained mid-context speed |
| Live agentic sessions (`150K–205K`) | 150K–205K | 65 turns | **193.3** median / **188.4** mean | Virtually flat out to 205K |
| C++20 Code Gen (`low`, `temp=1.0`) | Short | 700 tok | **209.8 tok/s** | Coupled DFlash-2 (`budget=1024`) |
| Technical Prose (`off`, `temp=0.7`, `pp=1.5`) | Short | 500 tok | **166.3 tok/s** | Non-thinking sampled prose |
| OpenAI Tool Calling (`off`, `temp=0.0`) | Short | 5/5 (100%) | **176.5 tok/s** | Short ~30-tok JSON tool calls |

### 2. Apples-to-Apples Engine Comparison (Greedy `temp=0`, `off`, 400 tok)

Identical prompts (`prose`, `code`, and templated step-by-step `arith`metic) and cold prefill prompts run on the same RX 7900 XTX and `IQ3_S` quant:

| Engine | Prose | Code | Arith (greedy)* | Mean Decode | Cold Prefill (~3–4K) | Cold Prefill (~12–13K) |
|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp` ROCm (no spec) | 95.8 | 96.5 | — | 96.2 t/s | — | — |
| `llama.cpp` ROCm (`DFlash-2 n=3`) | 96.2 | 135.1 | 185.4 | 138.9 t/s | 2,742 t/s | 3,028 t/s |
| `llama.cpp` Vulkan (`DFlash-2 n=3`, Q8 256K) | 106.8 | 146.5 | 201.6 | 151.6 t/s | 2,488 t/s | 2,603 t/s |
| Stock Strata (`0.1.75.2` IQ3_S baseline) | 159.3 | 186.5 | 191.7 | 179.2 t/s | 2,262 t/s | 2,560 t/s |
| **Strata-7900XTX (`q4-turbo-gfx1100`)** | **171.4** | **246.9** | **369.1** | **262.4 t/s** | **5,751 t/s** | **6,109 t/s** |

*\*`Arith (greedy)` is non-thinking (`off`, `temp=0.0`) repetitive Markdown arithmetic where DFlash-2 (`cap=8`) achieves 74.5% acceptance (5.13 tok/window). Likewise, greedy JSON extraction reaches **349.8 tok/s** and greedy Python code gen reaches **301.4 tok/s**.*

### 3. Long-Context Cold Prefill, Decode & NIAH Scaling (`1.4K → 170K`)

Exact C++ engine timings (`strata serve: prompt ...`), cold prefill + 280-token summary + Needle-in-a-Haystack retrieval:

| Context | Cold Prefill | Cold TTFT | Decode at Depth | NIAH Recall |
|---:|---:|---:|---:|:---:|
| 1,395 tok | 3,853 tok/s | 0.36 s | 207.1 tok/s | Pass |
| 5,308 tok | 5,694 tok/s | 0.93 s | 193.4 tok/s | Pass |
| 10,551 tok | 5,265 tok/s | 2.00 s | 184.1 tok/s | Pass |
| 21,369 tok | 5,965 tok/s | 3.58 s | 250.1 tok/s | Pass |
| 42,744 tok | **6,036 tok/s** | 7.08 s | 217.2 tok/s | Pass |
| 85,521 tok | 5,901 tok/s | 14.49 s | 221.6 tok/s | Pass |
| 169,993 tok | **5,591 tok/s** | 30.41 s | **189.9 tok/s** | Pass |
| **Warm KV Cache (42,798 tok)** | 42,775 reused | **0.20 s** (`35.6×` faster) | 288.7 tok/s | Pass |

### 4. Third-Party Evaluation Scorecard (Official Upstream Datasets)

| Benchmark | Split / Setup | Score | Mean Decode | Notes |
|---|---|---:|---:|---|
| **OpenAI HumanEval** | 20 stratified (`0..152`), `low` (`budget=768`, `temp=0.2`) | **20/20 (100.0%)** | 397.0 t/s* | *Suffix-match drafting boosts speed when echoing prompt docstrings (`91/91`–`173/175` suffix acc) |
| **OpenAI GSM8K** | First 25 test problems, `low` (`budget=1024`, `temp=0.6`) | **24/25 (96.0%)** | 332.8 t/s* | *Short structured math (`avg 46` think tok); 1 miss (`#12`: 12 vs 13) |
| **AllenAI ARC-Challenge** | First 30 test problems, `off` (direct 1-letter MCQ) | **29/30 (96.7%)** | 127.1 t/s | 1–2 token replies (single verify window overhead) |
| **NIAH (1.4K–170K)** | 7 depths, exact archival code recall | **7/7 (100.0%)** | 209.1 t/s | Zero retrieval drops out to 170K tokens |
| **OpenAI Tool Calling** | 5 multi-tool schema/argument checks (`off`, `temp=0.0`) | **5/5 (100.0%)** | 176.5 t/s | Exact function name & typed JSON arguments |

## Syncing With Upstream

```bash
git fetch upstream
git checkout main && git merge --ff-only upstream/main
git checkout q4-turbo-gfx1100 && git rebase main
```
