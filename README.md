<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tuning-for-an-rx-7900-xt">Tuning</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

> **About this branch.** This is the RX 7900 XTX / XT (`gfx1100`, RDNA3) branch of the engine. The fork's own description,
> benchmarks and recommended configuration are in **[README-7900XTX.md](README-7900XTX.md)** and stay the reference for
> what the fork claims. This README adds the tuning guide, the list of extra default-off switches, an independent
> measurement set with noise levels, the limits of those measurements and a [knowledge base](#knowledge-base) tool.
> Everything added here is off unless you set it.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

> On this branch the installers below are upstream's. To run the `gfx1100` engine of this branch, build it from source: [Build from source](docs/SOURCE_INSTALL.md) and the build command in [README-7900XTX.md](README-7900XTX.md#building-on-windows-rocm--hip-gfx1100).

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.28-windows-x64-setup.exe` · `Strata-0.2.28-linux-x86_64.AppImage` · `Strata-0.2.28-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

## Tuning for an RX 7900 XT

Labels used below: **MEASURED** = a paired A/B on real hardware with a stated noise level; **SCREEN** = one or two runs,
a lead and not a result; **CLAIMED** = a number taken from a document or commit message and not reproduced by us;
**UNVERIFIED** = reasoned or read from code only. Our hardware for every MEASURED number: RX 7900 XT 20 GB (`gfx1100`),
Ryzen 9 5950X, Linux, ROCm 10.2, Qwen4-35B-A3B `UD-IQ4_XS`, `q4_lite` engine, the fork's drafter and prefill settings.

1. **Start from the fork's configuration.** [README-7900XTX.md](README-7900XTX.md) lists the environment set, `--kv`,
   `--spec` and lookup flags. In our paired runs that set with the fork's engine was faster than our delivered engine (see the evidence table).
2. **hipBLASLt table.** The prompt path picks a GEMM solution per shape from `terminal/tools/hip/<arch>-hipblaslt-<version>.txt`
   (or the file named in `STRATA_HIPBLASLT_TUNING`). Solution ids belong to one hipBLASLt library build, so a table made on
   one build can be slower on another: on Linux ROCm 10.2 the fork's table loaded and cost prefill on the fork's own build
   (-6 %, MEASURED) and more on ours (-23.6 %, MEASURED). Re-tune on the ROCm you will run (`terminal/tools/hip/tune_hipblaslt.cpp`,
   steps in [AMD_HIP.md](docs/AMD_HIP.md)) and compare prefill with and without the table. This branch also carries a
   second, opt-in table `terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt` (the same rows plus the Qwen4 `q4_lite` shapes,
   tuned on ROCm 10.2); it is only used if you point `STRATA_HIPBLASLT_TUNING` at it and we have not shown that it is faster.
3. **`--prefill` chunk.** The fork recommends 4096; our paired runs used 8192 for both engines. We did not measure the
   difference (UNVERIFIED).
4. **Drafter.** Use the drafter runtime the fork documents; every arm of our runs used the same one.
5. **Measure before you keep a switch** with the method below. The [extra switches](docs/EXTRA_SWITCHES.md) are all off.

## Extra switches (all default off)

This branch adds 62 `STRATA_*` switches and a few build options on top of the fork; they are registered in
`terminal/data/settings-register.json` and described one by one in [docs/EXTRA_SWITCHES.md](docs/EXTRA_SWITCHES.md).
Where the fork's code and ours do the same job, the fork's version is the default and ours is reachable only through its
switch. Groups: the verify window and CPU experts (`STRATA_VERIFY_ECAP`, `STRATA_VERIFY_DEFER_CPU*`, `STRATA_LOOKAHEAD_GPU`,
`STRATA_WAIT_FUSE`, `STRATA_ROUTE_PUBLISH`, `STRATA_COMBINE_CPU`), the adaptive expert tier and prompt cache
(`STRATA_ADAPT_*`, `STRATA_PROMPT_TAIL*`, `STRATA_MSG_CKPT_TAIL`, `STRATA_CACHE_STATS`, `STRATA_REQ_TIMELINE`), decode and
prefill kernels (`STRATA_Q36_*`, `STRATA_RDNA_MMVQ_WAVE`, `STRATA_HIP_RAW_BUFFER_WEIGHTS`, `STRATA_GR_DOWN_PF`,
`STRATA_DQ_FAST`, `STRATA_HIPBLASLT_DESC_CACHE`) and the Inkling HIP engine (`STRATA_INK_*`). Build options: `-DSTRATA_MMQ=ON`
(HIP only, default OFF) compiles llama.cpp's MMQ kernels for the dense prompt projections; a default build compiles no MMQ
source and links no ggml. A grammar-constrained decoding library (`--grammar`, CPU only, off by default) is also included.

A switch that changes the text is called **lossy** in its register note and needs a quality check first
(a token-forcing comparison and a task gate); exact switches are checked by a bitwise or statistical parity test.

## Evidence

Paired A/B, same box, same pack, same drafter, same table. "Noise" is the spread of a repeat of the reference arm
(the null); a difference inside it is no difference. Percentages are higher-is-faster.

| Comparison | short decode | edit decode | prefill 3K | prefill 10K | prefill 64K | Label |
|---|---|---|---|---|---|---|
| The fork's engine + the fork's environment set, against our delivered engine (n=2, noise 0.07 / 0.05 / 1.07 / 0.72 / 0.16 %) | +8.5 % | +37.0 % | +83.5 % | +47.3 % | +29.6 % | MEASURED |
| The same comparison in an earlier card (edit-decode noise 23 %) | +7.5 % | +24.2 % (noise 23 %: not reliable) | +83.6 % | +46.8 % | +29.5 % | MEASURED, edit decode SCREEN; the later card (tight noise) is the reliable one |
| A third card (n=4): the fork's head + the fork's environment against our delivered engine (arm spread 2.19 / 17.8 / 0.65 %) | +7.39 % (every rep above) | +27.51 % (reps 287.6, 287.9, 244.4, 251.2 against 210.1, 210.0, 209.8, 210.1; bimodal) | +82.16 % | not run | not run | MEASURED |
| The same without `STRATA_SUFFIX_V2`, `STRATA_SUFFIX_SHADOW` and the lookup arguments (`--lookup-max-t 16 --lookup-sizes 10,12,16`), against our delivered engine (n=4) | +10.43 % | +5.76 % (reps 218.7, 218.5, 218.6, 232.6) | +84.52 % | not run | not run | MEASURED |
| Fork's full set against the same without suffix/lookup (n=4) | -2.75 % | +20.57 % (spread 17.8 %) | -1.28 % | not run | not run | MEASURED: the suffix/lookup set carries about +20.6 % of the edit-decode gain and costs about 2.75 % on short decode; prefill is unaffected |
| **Our changes on the fork's kernels**, merged tree with the fork's environment against the fork's head (n=2, noise 0.06 / 0.14 / 0.92 / 0.42 / 0.13 %) | +0.2 % | +0.3 % | +0.6 % | +0.5 % | +0.05 % | MEASURED: costs nothing |
| Two extra settings from our own default set (`STRATA_HIP_QUEUE_PRIME=nn`, `STRATA_EXP_MODE=8`) on top of the fork's set (noise 0.13 / 0.14 / 0.92 / 0.08 / 0.13 %) | -0.03 % | -0.05 % | -0.7 % | -0.2 % | -0.04 % | MEASURED: no gain (redundant next to the fork's set) |
| `STRATA_GDN_CHUNKED=1` instead of the fork's 2 (noise 0.58 / 0.14 / 0.92 / 0.08 / 0.13 %) | +0.45 % | +0.03 % | +0.25 % | -0.3 % | -0.02 % | MEASURED: no gain (redundant) |

So on this card the fork's engine with the fork's environment is faster than our delivered engine by the amounts above,
and the changes in this branch do not slow it down. This is consistent with the fork's claim of a large prefill and a clear decode advantage; we saw it on a different card class (RX 7900 XT 20 GB), which is an independent check, not a reproduction of the fork's own numbers.

Other results, all from our box:

| Result | Value | Label |
|---|---|---|
| The fork's hipBLASLt table on Linux ROCm 10.2 | -6 % prefill on the fork's build, -23.6 % on ours | MEASURED |
| `STRATA_HEAD_Q4` (Q4_0 LM head) | marginal speed; 10 of 25 requests changed text against 8 of 25 for a repeat of the same run | SCREEN |
| The fork's own 8 decode-only switches (`STRATA_GDN_AB_HIP`, `STRATA_GDN_BV8`, `STRATA_GR_DOWN_HIP`, `STRATA_GR_UP_HIP`, `STRATA_MTP_FUSE_PICK_HIP`, `STRATA_MULTI_BLOCK_ARGMAX`, `STRATA_ROUTER_HIP`, `STRATA_VERIFY_ASYNC_SAMPLE`) set alone, without the rest of the fork's environment, against our delivered engine | short decode -12.3 %, edit decode -18.2 % (noise 0.07 / 0.35 %); against the fork's head with no environment at all: edit +14.9 %. These switches pay off only together with the rest of the fork's set | MEASURED (n=2) |
| Greedy text, 25 requests, merged tree with the fork's environment against our delivered engine (latest card) | 8 of 25 differ; a repeat of our delivered engine against itself: 0 of 25 | MEASURED: more than the null |
| Greedy text, 25 requests, the fork's head with the fork's environment against our delivered engine (earlier card) | 4 of 25 differ; the null of that card was 8 of 25 | MEASURED: within the null |
| Qwen4 history task gate (100 tasks x 3 reps, temperature 0.2, margin 5 pts), the fork's engine against our delivered engine as reference | PASS: -1.3 pts, interval [-3.2, +0.3]; the fork reaches a successful answer sooner (time-AUC +0.060) | MEASURED (a gate shows "no measurable loss", not equality) |
| Repeat of the same engine twice | 25 of 25 requests identical | MEASURED |

Items carried here with **no measured gain on RX 7900 XT / Qwen4 IQ4_XS**: the two extra settings and
`STRATA_GDN_CHUNKED=1` above. Every other switch was not part of this comparison; it is carried default off and was
not shown to be faster here (UNVERIFIED on this card). Any item can be dropped from this change on request.

## Limits

- One pack (Qwen4-35B-A3B `UD-IQ4_XS`), one card (RX 7900 XT 20 GB), one OS (Linux, ROCm 10.2), n=2 per arm in the latest card.
  Windows, the RX 7900 XTX 24 GB, other models (Qwen3.6, Inkling) and other quantisations were not measured in this comparison.
- In the latest card one engine start of the fork's head could not be matched against its expected launch line by the
  automatic environment check (the other starts and the process-environment check passed).
- Edit decode is the noisiest case; use the number with its noise (the earlier card's 23 % noise made its +24 % unreliable).
- **The large edit-decode gain depends on the suffix/lookup drafter settings** (`STRATA_SUFFIX_V2`, `STRATA_SUFFIX_SHADOW`, `--lookup-max-t`, `--lookup-sizes`) and varies a lot between engine starts (244 to 288 tok/s in one arm); the prefill and short-decode gains do not depend on them. The register notes describe `STRATA_SUFFIX_V2` / `_SHADOW` as not acting on HIP unless the NVIDIA bundle is requested, but in this HIP build removing them (together with the two lookup arguments) changed edit decode: observed, worth documenting. We removed the two switches and the lookup arguments together, so we have not separated which of the three acts.
- **Text is not bit-identical.** The greedy answers of the two engines differ on some requests (above), and the null (the same engine against itself) differs between cards (0 of 25 and 8 of 25: batching and drafting are not deterministic), so we do not call either engine exact against the other. The task gate above found no measurable loss.
- On a Windows PC with ROCm 6.2 the tree compiles for `gfx1100` with `-DSTRATA_GEOMETRY=q4_lite`, except
  `native_router.cu`, which needs the compiler of ROCm 10.2 (a DPP intrinsic); it was built and run on ROCm 10.2.
- The GPU parity tests of the added kernels were not part of this comparison (UNVERIFIED here).

## How to reproduce

Run two builds (or one build with two environments) as a paired A/B: reference, candidate, candidate, reference (forward and
reverse order) and a late repeat of the reference arm; the difference between the two reference runs is the noise level.
Use the same pack, drafter, table and `--prefill`, one request at a time, and cases of short decode, a code edit and
prompts of 3K, 10K and 64K tokens. Keep only fast-regime starts (discard a start whose cold prefill is far below your
normal one). Report each case as a percentage with its noise, and call a difference real only if it is clearly above the noise.
For a lossy switch also compare text against a repeat of the reference and run a token-forcing check. More in
[docs/EXTRA_SWITCHES.md](docs/EXTRA_SWITCHES.md#how-to-measure-a-switch).

## Knowledge base

`tools/kb/fork_kb.py` builds a SQLite knowledge base of the public commits and READMEs of every fork of the upstream repository
(read-only GitHub API; `--help` and `--dry-run` make no network call), and `tools/kb/engine/` holds the method for the wider
engine ecosystem. See [docs/KNOWLEDGE_BASE.md](docs/KNOWLEDGE_BASE.md).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

