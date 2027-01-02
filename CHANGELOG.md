# Changelog

Each release's notes as they were written then; numbers are from that release's build and date. Current numbers are in the
[README](README.md), older comparison tables in [docs/results.md](docs/results.md).

## v0.8.1 (not released yet)

Fixes only; speed and settings are those of v0.8.0.

- **NVIDIA: a crash ("illegal memory access") at the start of a prompt** was possible while the expert cache lends VRAM to the prompt. Seen on a card on
  PCIe 4.0 x4 with a development build; v0.8.0 has the same code.
- **Qwen4 without a GPU** crashed at the start with files that keep some matrices in 16 bits, such as Q4_K_M.
- **A cache too small for one token's experts** could crash at the start when the RAM is filled with experts.
- **Linux: the CPU threads follow the CPU limit of a container or service** (`docker --cpus`, systemd `CPUQuota=`). Before, there was one thread per core
  whatever the limit. Qwen4 on an RTX 5070 Ti with 3 of 6 cores allowed: 41 -> 59 tok/s without drafts
  ([#15](https://github.com/ewhacc/tandem.cpp/issues/15)).
- **Linux: SSD reads the kernel refuses for the graphics driver's memory** now go through ordinary memory. Before, they fell back to the mapped file without a
  message (the idea is from pumasight, [#15](https://github.com/ewhacc/tandem.cpp/issues/15)).
- A draft-head file given as the main model (`-m`) gets a clear message. It crashed before.
- A crash no longer writes the pinned expert memory, often tens of GB, to a core dump.

## v0.8.0 (2026-12-29)

The Qwen4 release: faster decode and prompts on every card we tested. Numbers are Qwen4-35B-A3B UD-Q4_K_XL unless they name another model; full
tables: [docs/results.md](docs/results.md#v080-rows-2026-12-29).

**Speed**

- **Decode without a stop per layer** (NVIDIA RTX 20 series and newer, RAM that holds the experts): the GPU no longer waits for the CPU at every
  layer to ask which experts are cached. `LLAMA_MOE_ZERO_SPLIT=0` turns it off.
- **The GPU does more at once:** it loads the next layer's weights into its own cache while it waits for the CPU, runs small jobs side by side, and
  many small kernels are merged.
- **A 32 GB card holds all experts of the 36 GB file.** The n-gram table stays in RAM and no longer counts as VRAM.
- **Prompts of 4k tokens and more run layer by layer**, so each expert crosses the PCIe link once per prompt (`LLAMA_LAYER_MAJOR=0`: off). **Prompts of 1k to 2k
  tokens copy only the experts they use** (8 GB cards and larger; `LLAMA_MOE_STREAM_USED=0`: off; the idea is from Basalt).
- **Drafts follow the head's confidence:** up to 4 tokens, fewer when it is unsure (`TANDEM_VAR_DRAFT=0`: off).
- **8-bit matrices have their own prompt kernel on RTX 50 cards**, after Basalt's (MIT, Jesús Gulfo).
- **The CPU part is faster:** Q4_K, Q5_K and Q6_K experts are unpacked once for all tokens that share them (`LLAMA_MOE_CPU_KQ=0`: off).

- **Qwen3.8 gains less** (IQ3_S with its MTP head): RTX 5070 Ti + 64 GB 72 -> 79 tok/s, a 16k-token prompt 9.4 -> 6.2 s; RX 7900 XTX 64 -> 69 tok/s.
  DeepSeek-V4.1 IQ2_XS on the same PC, larger than its RAM: 9.0 -> 10.7 tok/s. On an RTX 5090 with 128 GB, these models and gpt-oss-120b decode about as before.

**Small cards and little RAM**

- **6 and 8 GB cards:** the MTP head shares the model's expert cache, and the word embedding stays in RAM. On 6 GB, long prompts no longer run in batches of 256 tokens
  (`TANDEM_SHARE8=0`, `LLAMA_MTP_GRAFT=0`, `TANDEM_PROMPT6=0`: off).
- **8 GB card with 16 GB of RAM (Linux):** more of the RAM holds experts (`TANDEM_LOWRAM8=0`: off).
- **Windows with a model larger than RAM:** long prompts and missed experts are read from the SSD in parallel. RTX 3060 Ti + 16 GB of RAM: decode without
  drafts 12 -> 17 tok/s, a 22k-token prompt about 100 -> 16 s.
- 6 GB laptop cards that report a little under 6 GB no longer get the 4 GB settings.

**Fixes**

- **AMD: the server could freeze for seconds to minutes when RAM was nearly full.** The driver stops the GPU when Linux takes back pages of the model file that the GPU
  is using; the n-gram table is now read from memory of its own. v0.7.3 has this bug too.
- **NVIDIA on Linux: pauses of seconds when the experts fill much of the RAM.** Linux kept trying to move CUDA's pinned memory
  (`GGML_CUDA_HOST_ANON=0`: old allocation).
- **A long prompt could leave a layer without expert cache for the rest of the session** (#13, reported by cristiancabeza262-code).
- **Inkling-2-Mini:** wrong cache accounting, a compute buffer far too large, and wrong answers on long prompts (#12, by Krishna Aswani).
- Short follow-up questions took 5 to 20 s on small cards with little RAM; now under 1 s.
- The model's own MTP layer drafts as fast as a separate head (its experts ran on the CPU). `LLAMA_MTP_EXPS_GPU=0`: old placement.
- `tandem-server`: an `-ot` that does not touch experts no longer turns the expert cache off. `--spec-draft-n-max 0` means no drafts.

**New options**

- DFlash 2 drafters work with Qwen4 (opt-in). In our tests they were faster than the MTP head only for maths on an RTX 5090.
- `tandem-run.py` also measures no drafts on the first start and keeps the faster setup.

## v0.7.3 (2026-12-18)

- **New: `tandem-server`.** The same server as `llama-server` and the same flags, with tandem.cpp's defaults: it reads the
  model, your GPU memory and RAM, and adds what `tandem-run.py` would (the expert cache when the model does not fit in
  VRAM, the RAM rules, the MTP head when one is next to the model), but only the flags you did not set. It prints each one
  with its reason; `--tandem-plan` prints them and the equivalent `llama-server` command without starting. Works on AMD too
  (`tandem-run.py` is NVIDIA-only for now). `llama-server` keeps llama.cpp's defaults and says so in one line at startup.
  Same speed as the launcher's command: Qwen4-35B, 16 GB card + 64 GB: 270 tok/s both; RX 7900 XTX 24 GB + 64 GB: 177-179.
- **Faster long prompts with 16 GB of RAM (Linux).** When the RAM left beside the model is small (under 4 GB), long
  prompts read Qwen4's n-gram table rows straight from the file instead of through the page cache. Qwen4-35B, 16 GB card +
  16 GB: 16k-token prompts start in 8.7 s on average (was 12.4, up to 17). Same answers; machines with more RAM are
  unchanged. `LLAMA_PLE_DIRECT=0` turns it off, `=1` forces it on.
- If one of the expert cache's internal waits ever lasts over 30 s, the log names it (to find hangs).
- **Fix: gpt-oss-120b with its EAGLE3 draft ran out of GPU memory on the first request** when the expert cache filled the
  card (RTX 5090 32 GB). The cache now leaves 1 GB for an EAGLE3 draft's working memory instead of 512 MB.
- **Fix: builds with CUDA 12.x again** (12.8 failed, issue #7). The batched copy for long prompts now needs CUDA 13; with
  CUDA 12 the copies go one by one.
- **Fix: Windows crash with the expert cache (issue #7, patch by the reporter).** On Windows the GPU read the per-layer
  embedding rows through a host pointer that is not valid on the device there. Linux output is unchanged (byte-identical).
- **Fix: the core count on multi-die AMD CPUs (issue #9).** A Threadripper 2970WX (24 cores) was counted as 6, so the launcher
  picked the few-core settings (one draft less, no EAGLE3). It now counts sibling sets from sysfs.
- **Fix: Qwen4-35B on 6 GB cards ran out of GPU memory on long prompts** (Reddit report: RTX 3060 Laptop 6 GB, 64k context,
  out of memory at start). The small-card rules started below 6 GB, so 6 GB cards got the settings for bigger cards, and a
  16k-token prompt crashed the server at any context. 6 GB cards now process prompts 256 tokens at a time (`-ub 256`).
- **Fix: crashes with the expert cache, the MTP head and a long `-c` (issue #11).** Qwen4-35B + MTP head on a 16 GB card at
  `-c 163840`: the server ran out of GPU memory after a long prompt (an 8k prompt was enough on our 16 GB card), or
  crashed later. Three causes, all fixed:
  - the cache did not leave room for the head's KV cache (320 MiB at that context); it now does;
  - the head's working memory, which grows during a long prompt, was not handed back before the cache took its memory back;
  - when the cache had slightly fewer slots to lend for prompts than it wanted, lending switched off entirely, and the next long
    prompt failed. It now lends what it has when that covers the prompt's buffers, and otherwise processes prompts 512 tokens
    at a time (slower prompts, no crash; the log says so).

  After a failed allocation the server no longer crashes on the next request. If another program takes the GPU's memory
  mid-session, the server can still stop with a CUDA out-of-memory error, as llama.cpp does.
- The launcher now starts `tandem-server` when it is built (it prints tandem-server's plan); `--server-bin llama-server`
  keeps the full command line.
- **Qwen4-35B: the MTP head and the model's own MTP layer.** Recent Qwen4 GGUFs carry an MTP layer of their own, but the
  separate head drafts faster in tandem.cpp (16 GB card: 221 vs 169 tok/s; 8 GB: 112 vs 69; same weights). The launcher
  therefore keeps the head and offers it in the same download prompt as the model, with one line saying why (`--no-draft`
  skips it; `--draft gguf` uses the model's own layer). `tandem-server` uses the head when it finds one next to the model,
  and otherwise drafts with the model's own layer instead of not drafting (it says so, and notes the MTP weights from before
  Qwen's 2026-12-07 update).
- **Fix: drafting with the model's own MTP layer (`--spec-type draft-mtp` without `-md`) ran out of GPU memory with the
  expert cache.** The cache now leaves the same room as for a separate head.
- On cards under 6 GB, the MTP head is left out unless you give it (`-md`): on 4 GB its memory is worth more as expert cache.
- The expert-sharing tuner's file is kept in `%LOCALAPPDATA%\tandem\` on Windows.
- If the GPU waits over 2 s for the CPU's experts, the log says so.

Checked against v0.7.2 on the same machines (Qwen4-35B UD-Q4_K_XL + MTP head, short chats and a 16k-token prompt): same speed
and correct-answer rate (within 1%) on an RTX 5090, a 16 GB and an 8 GB card, and a GTX 1070 8 GB (Pascal, CUDA 12.9). AMD was
last measured with v0.7.2; the changes above are not AMD-specific.

## v0.7.2 (2026-12-15)

- **Fix: long prompts crashed on AMD GPUs.** The automatic expert cache left too little GPU memory for a long prompt's
  temporary buffers on ROCm, and the server stopped with "out of memory". It now keeps room for them. Qwen4-35B, RX 7900 XTX
  24 GB + 64 GB: 16k-token prompts start in 7.8 s; decode 173 tok/s (was 179 for short chats, at the cost of 1.2 GB of
  cache). `LLAMA_MOE_PROMPT_RESERVE_MIB` sets the room by hand. NVIDIA cards are unchanged.
- If a GPU allocation still runs out of memory, cached temporary buffers are released and it is retried once, instead of
  stopping the server.

## v0.7.1 (2026-12-15)

- **Fix: builds on Windows again.** v0.7.0 did not compile with MSVC (a Linux-only header).
- **Fix: builds for GTX 10-series (Pascal) cards.** v0.7.0 used a GPU instruction that needs an RTX 20-series or newer.
  Pascal needs CUDA 12.x (CUDA 13 dropped it). Tested on a GTX 1060 6 GB + 32 GB, Windows: Qwen4-35B UD-Q4_K_XL with the
  MTP head, 25.1 tok/s.
- No other changes; speed on other cards is the same as v0.7.0.

## v0.7.0 (2026-12-14)

- **Faster decode when part of the model runs on the CPU.** The GPU now keeps the experts that are used most often, not the
  ones used last. Qwen4-35B, 8 GB card + 32 GB: +20%; DeepSeek-V4.1 IQ2_XS, RTX 5090 + 128 GB: +5%.
  `LLAMA_MOE_VRAM_RULE=lru` gives the old behaviour.
- **Qwen4-35B: Qwen's new MTP head (Dec 7) and a smaller draft head.** The new head drafts better (+16% decode on a 16 GB
  card); if you downloaded yours before Dec 7, download it again (`tandem-run.py` warns you). The draft head now takes less
  GPU memory, which leaves more room for experts (+3%). 16 GB card + 64 GB: 274 tok/s (Strata v0.2.30: 253); with 16 GB of
  RAM: 266 (Strata 111); 8 GB card + 16 GB: 85 (Strata 20).
- **Long prompts start sooner when RAM is tight.** Qwen4-35B, 16 GB card + 16 GB RAM, 16k-token prompt: 22.6 → 11.6 s.
  `LLAMA_MOE_ARENA_TRIM=0` gives the old behaviour.
- **No more occasional slow runs.** About one run in four of Qwen3.8 on an RTX 5090 stayed on a slower path for the whole run;
  that no longer happens (+3.4% on average). `LLAMA_MOE_GATE_START=1` gives the old behaviour.
- **Faster GPU kernels for Qwen4-35B**, with the same output: each decode step 3.5% shorter.
- **Fix: 32k-token prompts on 8 GB cards** ran out of memory in v0.6.1; they now run.

Older models, re-checked against v0.6.1 the same day (decode tok/s): Qwen3.8 IQ3_S 79.0 → 82.3 (16 GB card + 64 GB), 189.4 →
191.2 (RTX 5090), 66.7 → 68.4 (RX 7900 XTX); DeepSeek-V4.1 IQ2_XS 13.0 → 12.9; Maya-XS 60.4 → 59.4.

## v0.6.1 (2026-12-11)

- **Fix: long prompts failed on 8 GB cards.** With a small expert cache (about 2 GB), lending cache slots to the prompt's
  compute buffers came up a few MiB short and switched itself off, so prompts of several thousand tokens failed with "failed to
  allocate compute pp buffers". Each cache group now keeps fewer slots during prompts when needed (`LLAMA_MOE_LEND_KEEP` still
  sets it by hand). Qwen4-35B, 8 GB card: 16k-token prompts start in 5.8 s (32 GB of RAM) and 8.0 s (16 GB). Other setups
  are unchanged (16 GB card + 64 GB: 218.6 / 217.2 vs v0.6.0 219.5 / 218.2, the same lending).
- README: Qwen4-35B-A3B by card and RAM (16 / 8 GB cards, 64 / 32 / 16 GB of RAM) against Strata and llama.cpp.

## v0.6.0 (2026-12-11)

- **A full fork of llama.cpp** instead of a patch, based on `0a069810e` (2026-12-05). Where llama.cpp built the same thing since
  our last base (deterministic top-k ties, GDN state replay, a CPU path in its own MoE cache, duplicate expert IDs on CUDA), we
  took its version; our expert cache, layer-at-a-time prompts, MTP and server changes are ported on top. Decode within ±2% of
  v0.5.3 on a 16 GB card with 64 and 32 GB, an RTX 5090 with 128 GB, and an RX 7900 XTX.
- **Qwen4-35B-A3B** with launcher entries (`qwen4-35b`, `qwen4-35b-iq4xs`): MTP head with 3 drafts, the 11 GB n-gram table read
  on demand. 16 GB card + 64 GB: 218.7 tok/s (llama.cpp 76.4, Strata v0.2.28 238.3); with 16 GB of RAM: 190.1 (Strata 99.7, 2026-12-11; llama.cpp 95.7 on 2026-12-06).
- **Windows build** (MSVC + CUDA): RAM size from the Windows API, Windows power throttling turned off for our threads
  (`LLAMA_MOE_WIN_ECOQOS=1` keeps it), P-core pinning opt-in (`LLAMA_MOE_CPU_PIN=1`). RTX 3050 Laptop 4 GB with 32 GB:
  12.3–12.4 tok/s on Qwen4-35B.
- New, off by default, turned on by the launcher for Qwen4-35B:
  - `LLAMA_MOE_VRAM_FREQ=auto`: the expert cache evicts by a decayed use count instead of least recent use, when the experts
    outside VRAM exceed half the RAM. Qwen4-35B with 16 GB of RAM and a 3–7 GB cache: +12–22%; neutral on the 4 GB laptop. As
    a default for every model it cost 22–25% on Qwen3.8 and DeepSeek-V4.1 at 64 GB, so it stays opt-in.
  - `LLAMA_MOE_DRAFT_CUT=auto`: one draft fewer when the expert cache holds less than half the experts (Qwen4-35B with a 3 GB
    cache: +8%; Qwen3.8 on an RX 7900 XTX: -5%, so opt-in).
- The web UI built into llama-server is pinned to llama.cpp b13005's (the fork's build numbers are not llama.cpp's).
- Removed llama.cpp's `docs/moe-cache.md` and `scripts/moe-cache-tune.py`: they describe and tune llama.cpp's own expert cache,
  which tandem.cpp's replaces (same flag names, different behaviour). See [docs/tuning.md](docs/tuning.md).

## v0.5.3 (2026-12-05)

- **Long prompts up to 3× faster when the model is much bigger than RAM.** The prompt goes through the model one layer at a time
  (each expert read about once per prompt instead of once per batch), turned on automatically only when the experts outside
  VRAM exceed the RAM. Qwen3.8 IQ3_S on a 16 GB card with 32 GB, 15.7k tokens: 51 → 19–30 s (6k: 12–17 s), Strata v0.2.22 47 s
  the same day; DeepSeek-V4.1 IQ2_XS on 64 GB: 199 → 61 s (6k: 77 → 54 s); on an RX 7900 XTX with 64 GB, 6k: 134 → 88 s.
  Output is the same as before. In that mode 1 GiB more RAM is kept free (decode on the 32 GB row ~3% lower: 46–49 tok/s).
- Top-k on CUDA and ROCm gives the same result on every run when scores tie (it picked tied elements in thread arrival order;
  the sparse-attention indexers of Qwen3.8 and DeepSeek-V4.1 then selected different keys from run to run).

## v0.5.2 (2026-11-27)

- **The split tuner is steadier.** It compares the settings side by side many times and moves only when one is clearly
  faster, so a fresh start lands on the same setting every time instead of wandering (one PC moved 7 times in a run before).
  On a 16 GB card with 64 GB, Qwen3.8 IQ3_S finds its faster setting in the first run: 76–77 tok/s in three fresh runs, 79
  from the second. Settings worth only ~2% stay at the rule.

## v0.5.1 (2026-11-27)

- **The CPU/upload split now tunes itself on your PC and remembers it.** While it runs, tandem.cpp tries uploading slightly more
  and slightly fewer of the missed experts than the rule says, and moves when the same side wins twice. The result is saved per
  model, GPU, RAM and thread count in `~/.cache/tandem/share-tune.tsv` and used from the next start. On a 16 GB card with 64 GB,
  from the second run: Qwen3.8 IQ3_S 74 → 80 tok/s, IQ4_XS 47.6 → 50.5. The first run is about the same as v0.5.0.
  `LLAMA_MOE_SHARE_TUNE=0` turns it off; `LLAMA_MOE_TUNE_FILE` moves the file (`0`: no file).

## v0.5.0 (2026-11-23)

- **Up to +15% decode when the model is bigger than RAM.** The experts VRAM evicts are copied back to RAM on a second stream
  while the GPU computes, instead of in line with the uploads (Maya-S on 128 GB 25.2 → 29.0 tok/s, on 64 GB 8.6 → 9.4;
  DeepSeek-V4.1 IQ2_XS on 64 GB 12.5 → 13.1).
- **2× decode when the model just misses fitting in RAM.** Once the RAM store holds every expert, the CPU keeps computing its
  share of the misses instead of uploading all of them (Qwen3.8 IQ4_XS on a 16 GB card with 64 GB: 24.7 → 49.5 tok/s).
- **Faster long prompts when most of the model is in RAM:** layer streaming now also runs when part of the model is on the SSD,
  reading each layer's missing experts one layer ahead (Maya-S on 128 GB, 15.7k tokens: 30–40 → 20–26 s).
- Under a memory limit (Docker, systemd), the RAM store is sized to the limit instead of the host's RAM.
## v0.4.0 (2026-11-18)

- **Long prompts faster again: layer streaming.** A prompt batch of more than 1024 tokens uses every expert of every layer,
  so tandem.cpp now copies the whole next layer into VRAM while the current layer computes (the experts in the VRAM cache
  from there, the rest from RAM, in one batched copy per layer), instead of copying each layer's experts after its router has
  run. The copies hide behind the compute. Time to first token (prompt tok/s), the same prompts as in v0.3.0:

  | Prompt | v0.3.0 | **v0.4.0** | Strata / Maya |
  |---|---|---|---|
  | Qwen3.8 IQ3_S + MTP, 15.8k tokens, RTX 5070 Ti 16 GB + 64 GB | 15.1 s (1,047) | **9.3–10.2 s (1,550–1,700)** | Strata 11.7 s (1,354) |
  | Qwen3.8 IQ3_S + MTP, 15.8k tokens, RTX 5090 + 128 GB | 7.4 s (2,140) | **4.4 s (3,590)** | Strata 2.2 s (7,200) |
  | DeepSeek-V4.1 Maya-XS, 15.7k tokens, RTX 5090 + 128 GB | 16.5 s (953) | **8.6 s (1,830)** | Maya 9.5 s (1,656) |
  | DeepSeek-V4.1 Maya-XS, 5.6k tokens, RTX 5090 + 128 GB | 6.5 s (856) | **4.4 s (1,270)** | Maya 7.8 s (713) |

  It needs every expert outside VRAM in pinned RAM (the model fits in RAM, or the RAM store holds the rest) and one GPU;
  a model read from the SSD (DeepSeek-V4.1 IQ2_XS on 64 or 128 GB) keeps the v0.3.0 path, which is faster there. The two
  layer-sized staging buffers are borrowed from the expert cache during the prompt, like the larger batch buffers. Decode is
  unchanged (RTX 5070 Ti, four interleaved cells each: Qwen3.8 72.6 / 73.4 vs 73.5 / 73.6 tok/s with 512-token prompt batches,
  DeepSeek-V4.1 12.3 / 12.2 vs 12.6 / 12.5). Exact. `LLAMA_MOE_STREAM=0` turns it off.
- **8192-token prompt batches for models with large layers**, chosen automatically: with one GPU and more than 2 GiB of experts
  per layer (DeepSeek-V4.1), a long prompt is limited by the PCIe link, and twice the batch copies each layer half as often
  (Maya-XS above: 11.5 → 8.6 s). Qwen3.8's 1 GiB layers keep 4096. `LLAMA_MOE_UBATCH=N` sets it.
- **Warm start** (documented now, works with the faster prompts): `LLAMA_MOE_HOT_SAVE=hot.txt` writes the experts a session
  used when the server exits, and `LLAMA_MOE_HOT_LIST=hot.txt` puts them in VRAM at the next start, so the first request
  does not start from an empty cache.
- Fixed in the VRAM borrowing: a cache split into several groups (Qwen3.8 has 7) could lend too little for 8192-token batches
  and ran out of memory; it now lends from as many groups as needed.

## v0.3.0 (2026-11-16)

- **Prompts 2–6× faster.** With an expert cache, prompts now run in 4096-token batches instead of 512. Each batch has to
  bring every expert it uses into VRAM, so a 16k-token prompt used to load the experts 31 times; now 4 times. The larger
  batch needs more VRAM for its buffers: it **borrows** that from the expert cache while a long prompt runs and gives it back
  for decode, so decode keeps its full cache (the VRAM is remapped in place: nothing is rebuilt, ~10–100 ms per prompt). Exact.
  Time to first token, RTX 5070 Ti 16 GB + 64 GB (i5-12400F), the same prompts for every engine:

  | Prompt | llama.cpp | tandem.cpp before | **tandem.cpp v0.3.0** | Strata v0.2.9 |
  |---|---|---|---|---|
  | Qwen3.8 IQ3_S + MTP, 5.5k tokens | 28.9 s | 12.4 s | **4.1–7.0 s** | 6.6 s |
  | Qwen3.8 IQ3_S + MTP, 15.8k tokens | 81.9 s | 35.1 s | **14.7–15.5 s** | 11.7 s |
  | DeepSeek-V4.1 IQ2_XS, 5.6k tokens | 722 s | 324 s | **53–103 s** | 58 s |
  | DeepSeek-V4.1 IQ2_XS, 15.7k tokens | 2012 s | 885 s | **189–201 s** | 57 s |

  On an RTX 5090 + 128 GB, Qwen3.8 at 15.8k tokens: 19.4 → 7.4 s (Strata 2.2 s). Decode after the prompt is unchanged on the
  5090; on the 16 GB card it is 72.1 vs 73.6 tok/s (four interleaved cells each, ~2%, near the noise). The borrowing needs
  CUDA's virtual memory management; on AMD (ROCm builds have it off) the cache is simply sized for the larger buffers.
  `LLAMA_MOE_UBATCH=0` restores 512-token batches.
- **Project Maya's DeepSeek-V4.1 GGUFs run on tandem.cpp** after a one-time conversion ([`tandem/tools/maya_ds41_convert.py`](tandem/tools/maya_ds41_convert.py),
  [below](docs/results.md#deepseek-v41-maya-s-and-maya-xs-the-same-weights-on-both-engines)): the same Maya-XS files on both engines, RTX 5090 + 128 GB,
  **tandem.cpp 60.3 / 59.4 tok/s vs Maya's 39.0 / 39.6** (1.5×, both without a drafter; Maya with its DSpark drafter: 54.9).
- Store mode: when the RAM store is a few slots short of holding every expert next to the VRAM cache, it now holds all but
  those few instead of none (`LLAMA_MOE_ARENA_FILL_PART=0`: the old behaviour).

## 2026-11-15 (second update)

- **Fixed: 128 GB of RAM with a model bigger than RAM (e.g. DeepSeek-V4.1) was killed at load or hung the PC.** On the Linux 7.0
  kernels we tested, part of RAM is a region that pinned memory cannot use (9 GiB on a 128 GB PC), but the kernel counts it as free, and
  the RAM store took it. The store now leaves it out and keeps 2 GiB + 1/64 of RAM free. It also switches on only where it
  helps: when it can hold every expert, or when the experts are larger than RAM. DeepSeek-V4.1 on 128 GB + RTX 5090 runs in
  mmap mode again (31.4 tok/s in today's check; the table row is 33.1, Strata 28.0). `LLAMA_MOE_STORE_AUTO=0` is no longer needed.
- **A big card in a small PC: VRAM and RAM hold every expert.** When the VRAM cache plus the RAM store can hold all the
  experts, they are placed at start (as many as fit in VRAM, the rest in RAM) and nothing is read from the SSD after that. Qwen3.8
  IQ3_S + MTP (78 GiB) on a 32 GB PC with an RTX 5090: **147 tok/s, up from 75**, first token 0.45 s;
  Strata 153–158 on the same PC (0.95×).
- **Faster first token in store mode.** Each expert upload's padding was read from the file, an SSD read per expert.

## 2026-11-15

- **Faster GPU work between the routing steps, on NVIDIA and AMD.** Three kernel changes in the shared CUDA/HIP code: the
  routing results come back to the CPU in one copy instead of three, a faster hyper-connection mixing kernel, and fused
  state copies. Qwen3.8 with one user, A/B on the same PC: RX 7900 XTX +2.5%, RTX 5070 Ti +1.3%. The 7900 XTX same-day table below now
  reads 68.6 tok/s (65.6 on 11-12).
  Exact; no setting needed (`LLAMA_MOE_RB_PACK=0` / `GGML_CUDA_CPY_RUN=0` turn two of them off).

## 2026-11-13

- **Big models on small PCs are much faster.** When a model is far larger than your RAM, tandem.cpp now uses VRAM and RAM
  together as one large expert cache, so far less has to come from the SSD. It switches on by itself; nothing to set.
  - Qwen3.8 (78 GiB) on a 32 GB PC with a 16 GB card: **34 tok/s, up from 29**. That's 2.3× llama.cpp and 1.13× Strata,
    with half Strata's SSD reads and a faster first token.
  - DeepSeek-V4.1 (139 GiB of experts) on a 64 GB PC: +7–10%, and **1.8× Strata** on a budget DRAM-less SSD.
  - Models that fit in RAM run as before. 2 GiB of RAM stays free for your other programs.
  - Details in [Results](docs/results.md); `LLAMA_MOE_STORE_AUTO=0` turns it off ([Defaults](docs/tuning.md#defaults-environment-variables)).

## 2026-11-11

- Models larger than RAM: prompt batches read their missed experts ahead with several threads, and misses read from the SSD
  keep the drive busy. DeepSeek-V4.1 on a 64 GB PC with a 16 GB card is now 1.9× the speed of llama.cpp and 1.4× Strata's (the earlier build was slower than llama.cpp).
- A launcher, `tandem-run.py`, that picks the flags for your machine ([Quick start](README.md#quick-start)).
- More GPU memory for the expert cache: the default reserve is 512 MiB (was 1024), and with `LLAMA_MTP_DRAFT_VOCAB` the MTP
  head's full output layer stays in host memory (only the vocabulary subset is on the GPU).
- The CPU path times its i-quant kernels once at startup and keeps the fastest for your CPU (Qwen3.8 IQ3_S: +4.5% on an i7-8700, +1.5% on an i5-14600KF).
- The CPU/upload split leaves a little more to the CPU (factor 2.25 instead of Strata's 1.85: +2.7% on a 14600K, level elsewhere).
- Pinned copies of the experts use huge pages when the RAM allows (a fragmented host lost up to 30% before).
- Fixes from [issue #2](https://github.com/ewhacc/tandem.cpp/issues/2) (2026-11-12): the CPU-expert threads sleep when idle
  (3.3 cores busy at idle before, 0.03 now), and the auto cache size leaves room for the pooled graphs, which grow with the
  context (long prompts on a 12 GB card ran out of memory).
- The CPU threads default (`LLAMA_MOE_CPU_THREADS`) now counts physical cores within the process's CPU set: CPUs without
  SMT or with E-cores got about half before (14600K: 13 threads instead of 9, level on speed; a 6-core/12-thread CPU is unchanged).
- The RAM rules (pinned experts, the per-layer embedding table, read-ahead) also see a container's memory limit (Docker or
  Podman with cgroup v2, or cgroup v1), not only a systemd scope's.
- Qwen3.8 with MTP keeps one recurrent state and replays the accepted tokens instead of a snapshot per draft position:
  315 MiB more for the expert cache, +2.8% on a 16 GB card (exact; `LLAMA_GDN_REPLAY=0` restores the snapshots).
- Fix (Qwen3.8 with MTP): after a speculative step that rejected draft tokens, a following batch of 64 or more tokens (the
  next turn's prompt) on Ampere, Ada or Blackwell GPUs started from the recurrent state that still included the rejected tokens.
