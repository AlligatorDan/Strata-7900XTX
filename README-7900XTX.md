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

## Syncing With Upstream

```bash
git fetch upstream
git checkout main && git merge --ff-only upstream/main
git checkout q4-turbo-gfx1100 && git rebase main
```
