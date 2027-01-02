# tandem.cpp

tandem.cpp is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs MoE models larger than your GPU, and larger
than your RAM too. The most-used experts stay in VRAM, the CPU computes part of the rest, and what the RAM cannot hold is read from the
SSD. It works with any MoE model llama.cpp supports, for one user at a time.

Version **v0.8.1** (2027-01-03: fixes only, same speed as v0.8.0), based on llama.cpp `0a069810e` (2026-12-05). Changes: [CHANGELOG.md](CHANGELOG.md). It is an independent
project, not affiliated with ggml-org; llama.cpp's own README is [docs/llama.cpp-README.md](docs/llama.cpp-README.md).

## Quick start

**Linux + NVIDIA**: [build](#build), then let the launcher download a model and choose the settings:

```
python3 tandem-run.py --model qwen4-35b      # or: qwen3.8, gpt-oss-120b, or --model /path/to/any-moe.gguf
```

**Windows, AMD, or your own files**: start the server yourself. Windows zips are on the
[releases page](https://github.com/ewhacc/tandem.cpp/releases).

```
tandem-server -m model.gguf -md draft.gguf   # -md: an MTP head or EAGLE3 draft, if the model has one
```

Both serve a web page and an OpenAI-compatible API at `http://127.0.0.1:8080` (API under `/v1`).

- `tandem-server` is llama-server with settings chosen for your GPU, RAM and CPU. A flag you give replaces its choice, and
  `--tandem-plan` prints what it would choose and why.
- `tandem-run.py` also downloads the model (it shows the size and asks first) and measures on the first start whether drafting pays off.
- `llama-server` is included too, with llama.cpp's own defaults.

## Build

```
git clone https://github.com/ewhacc/tandem.cpp && cd tandem.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server tandem-server
```

- **AMD (ROCm):** replace `-DGGML_CUDA=ON` with `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS=gfx1100` (gfx1100 = RX 7900 series).
  Keep `GGML_HIP_GRAPHS`: it is much slower without.
- **GTX 10 series:** needs CUDA 12.x; CUDA 13 dropped these cards.
- **Windows:** MSVC 2022 and CUDA, from a Visual Studio developer prompt, with `-G Ninja` added to the first cmake command.

## Speed: Qwen4-35B-A3B

Tokens per second, **tandem.cpp / best other engine** for each kind of text. The file is unsloth's UD-Q4_K_XL (36 GB) with the MTP head, one user,
temperature 0. Bold = faster. B = Basalt 0.10.0, S = Strata 0.2.44, P = PolyStrata poly.18.

| Card + RAM | Conversation | Prose | Code | JSON | First token, 4k prompt | 16k prompt |
|---|---|---|---|---|---|---|
| RTX 5090 32 GB + 128 GB | **447** / 390 B | **376** / 341 B | **614** / 515 B | **701** / 655 B | **0.30** / 0.33 s B | 1.01 / 1.01 s B |
| RTX 5070 Ti 16 GB + 64 GB | **256** / 241 S | **223** / 208 S | **292** / 278 B | 373 / **376** B | 0.82 / **0.65** s B | 2.19 / **2.13** s B |
| RTX 5060 Ti 16 GB + 128 GB, PCIe 4.0 x4 | **157** / 135 B | **132** / 117 B | **193** / 166 B | **231** / 210 B | 2.35 / **1.20** s B | 4.30 / **3.17** s B |
| RTX 3090 Ti 24 GB + 64 GB | 228 / **241** S | **200** / 197 S | 309 / **324** S | 353 / **388** S | **0.84** / 0.87 s S | 2.61 / **2.60** s S |
| 8 GB* + 64 GB | **157** / 144 B | **144** / 140 B | **149** / 142 B | 175 / 175 B | 1.08 / **1.00** s B | 2.30 / **2.13** s B |
| 6 GB* + 64 GB | **116** / 103 B | **108** / 97 B | **113** / 107 B | 124 / **134** B | 1.56 / **1.32** s B | **3.34** / 3.61 s P |
| 8 GB* + 16 GB (larger than RAM) | **114** / 103 B | **98** / 79 B | 71 / **79** B | 99 / **121** B | 4.1 / **3.9** s B | 8.4 / **8.0** s P |
| RX 7900 XTX 24 GB + 64 GB | 145 | 123 | 183 | 214 | 1.83 s | 7.03 s |
| GTX 1070 8 GB + 16 GB (larger than RAM) | 44 | 37 | 32 | 43 | 10.1 s | 38.1 s |

\* An RTX 5070 Ti with memory held back. A real 8 or 6 GB card is slower, on every engine.

All these PCs use dual-channel DDR4. Faster RAM (DDR5) should help most where the card cannot hold all the experts.

The same at **temperature 0.7**, where drafting is harder:

| Card + RAM | Conversation | Prose |
|---|---|---|
| RTX 5090 32 GB + 128 GB | **427** / 408 B | **362** / 353 B |
| RTX 5070 Ti 16 GB + 64 GB | **248** / 238 S | **214** / 203 S |
| RTX 5060 Ti 16 GB + 128 GB, PCIe 4.0 x4 | **150** / 131 B | **126** / 114 B |
| RTX 3090 Ti 24 GB + 64 GB | **224** / 221 S | **192** / 184 S |
| 8 GB* + 64 GB | **154** / 143 B | **144** / 138 B |
| 6 GB* + 64 GB | **112** / 105 B | **109** / 100 B |
| 8 GB* + 16 GB (larger than RAM) | **103** / 97 B | **98** / 85 B |
| RX 7900 XTX 24 GB + 64 GB | 142 | 118 |
| GTX 1070 8 GB + 16 GB (larger than RAM) | 41 | 36 |

- **Which engines were measured:** all three on the 5070 Ti rows, including the held-back ones; only Basalt on the 5090 and 5060 Ti; Strata and PolyStrata on
  the 3090 Ti, because Basalt runs on RTX 50 cards only; none on the last two rows.
- **Runs:** two per cell, one for our side of the 3090 Ti and 8 GB + 16 GB rows. The other engines' numbers in that last row are from the day before.
- Without drafts, per engine, and 1k prompts: [docs/results.md](docs/results.md#v080-rows-2026-12-29).

**Other models.** We checked these against v0.7.3 ([numbers](docs/results.md#other-models-against-v073)), not again against other engines
([older comparisons](docs/results.md#readme-tables-up-to-v073)):

- **Qwen3.8-Flash-Next** IQ3_S with its MTP head: 79 tok/s on a 5070 Ti (v0.7.3: 72), and long prompts start sooner. In our tests of v0.5.1 and v0.6.0,
  Strata was 5–13% faster when the model fits in RAM, tandem.cpp when it does not (16 GB card + 32 GB: 51 vs 31 tok/s).
- **DeepSeek-V4.1-Flash** IQ2_XS: as fast as v0.7.3 on a 5090 with 128 GB, 9.0 → 10.7 tok/s on a 5070 Ti with 64 GB. It beats Maya at decode, but Basalt is now well ahead (RTX 5090: 42 vs our 26 tok/s). This is what we work on next.
- **gpt-oss-120b:** decode as in v0.7.3, long prompts start a little sooner.

For a big card serving many users at once, use [Tandem-vLLM](https://github.com/ewhacc/tandem) instead.

## What's new in v0.8.0

- **Faster Qwen4 on every card we tested.** Against v0.7.3, conversation with drafts: GTX 1070 36 → 44 tok/s, 3090 Ti 196 → 228, RX 7900 XTX 126 → 145.
- **Prompts start sooner:** 16k tokens in 2.6 s on a 3090 Ti (v0.7.3: 3.7), 2.2 s on a 5070 Ti and 1.0 s on a 5090.
- **6 and 8 GB cards** use the MTP head without giving up expert cache, and draft only as far as the head is sure.
- **Fixed: on AMD, the server could freeze for seconds to minutes when RAM was nearly full** (v0.7.3 has this bug too).
- **Fixed: pauses of seconds on Linux with NVIDIA cards** when the experts fill much of the RAM.
- **Inkling-2-Mini** runs correctly on small cards, thanks to Krishna Aswani (#12).

Full list: [CHANGELOG.md](CHANGELOG.md).

## Which model file

| Your RAM | Model and file | Size | Get it with |
|---|---|---|---|
| 16 GB or more | Qwen4-35B-A3B [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 36 GB | `--model qwen4-35b` |
| 16 GB or more, a little faster | Qwen4-35B-A3B [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 32 GB | `--model qwen4-35b-iq4xs` |
| 32 to 64 GB | Qwen3.8-Flash-Next [IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 78 GiB | `--model qwen3.8` |
| 64 GB | gpt-oss-120b [MXFP4](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF) | 59 GiB | `--model gpt-oss-120b` |
| 64 GB, slow | DeepSeek-V4.1-Flash [IQ2_XS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | 139 GiB of experts | `hf download` |
| 128 GB, better quality | Qwen3.8-Flash-Next [IQ4_XS or Q4_K_M](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | 91 or 111 GiB | `hf download` |

The quality of each file, more choices and the download commands for use without the launcher:
[docs/results.md](docs/results.md#which-model-file-quality-and-downloads). If your Qwen4 MTP head is from before 7 December, download it again.

## Limits

- **One user at a time.** Parallel requests work but gain little. Several GPUs work with `-sm layer`, not tuned for speed.
- **Greedy output can differ between runs** when experts are split between CPU and GPU, because the two round differently. Accuracy is unchanged.
- **`tandem-run.py` is for Linux + NVIDIA.** On Windows and AMD use `tandem-server`.
- **Tuning went mostly into NVIDIA cards.** AMD was tested on one RX 7900 XTX, Windows on an RTX 3050 laptop, an RTX 3060 Ti and a GTX 1060.
- **Models larger than RAM depend on your SSD.** Use a fast NVMe drive.
- **Qwen4 on 6 GB cards:** drafting turns itself off above `-c 32768`, where the expert cache needs the memory more. On 4 GB cards it is always off.

Every flag and setting: [docs/tuning.md](docs/tuning.md).

## Licence and credits

MIT, see [LICENSE](LICENSE). tandem.cpp is a fork of llama.cpp, MIT-licensed by the ggml authors. The 8-bit matrix kernel for RTX 50 cards follows
[Basalt](https://github.com/jesdga95/basalt)'s (MIT, Jesús Gulfo), and so does the way 1k–2k prompts load their experts. If you use ideas from tandem.cpp in your own
project, a link back is appreciated.
