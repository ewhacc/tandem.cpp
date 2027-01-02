// tandem-server: llama-server with tandem.cpp's defaults.
//
// Same server, same flags. Before starting, it reads the model's GGUF header, the GPUs' memory and the RAM, and adds the
// flags tandem-run.py would choose (the expert cache for a MoE that does not fit in VRAM, the RAM rules, the MTP head when
// one is found next to the model or the model's own MTP layer), but only those the user did not set. It prints one line per default with the reason.
// llama-server keeps llama.cpp's own defaults; both accept every flag.
//
//   tandem-server -m model.gguf [any llama-server flags]
//   tandem-server --tandem-plan -m model.gguf ...   print the plan and exit
//   TANDEM_NO_DEFAULTS=1 tandem-server ...           add nothing (same as llama-server)
//   TANDEM_ASSUME_VRAM_GIB / _RAM_GIB / _CORES        plan for another machine (with --tandem-plan)

#include "ggml-backend.h"
#include "gguf.h"
#include "../../src/llama-moe-cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#include <unistd.h>
#endif

int llama_server(int argc, char ** argv);

namespace fs = std::filesystem;

static constexpr double GiB = 1024.0 * 1024.0 * 1024.0;

struct tandem_args {
    std::vector<std::string> v;

    // a flag counts as set if any spelling is present, as "-x" or "-x=..."
    bool has(std::initializer_list<const char *> names) const {
        for (const auto & a : v) {
            for (const char * n : names) {
                const size_t l = strlen(n);
                if (a == n || (a.size() > l && a.compare(0, l, n) == 0 && a[l] == '=')) {
                    return true;
                }
            }
        }
        return false;
    }

    std::string value(std::initializer_list<const char *> names) const {
        for (size_t i = 0; i < v.size(); ++i) {
            for (const char * n : names) {
                const size_t l = strlen(n);
                if (v[i] == n && i + 1 < v.size()) {
                    return v[i + 1];
                }
                if (v[i].size() > l && v[i].compare(0, l, n) == 0 && v[i][l] == '=') {
                    return v[i].substr(l + 1);
                }
            }
        }
        return "";
    }
};

// True if any -ot pattern matches an expert tensor (the loader regex-searches tensor names): only then did the user place
// the experts. "-ot ^token_embd\.weight=CPU" or "-ot attn=CUDA1" leaves the expert-cache default on. A pattern that does not
// compile counts as placing them (the server will report it).
static bool ot_places_experts(const tandem_args & a) {
    static const char * kinds[] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"};
    for (size_t i = 0; i < a.v.size(); ++i) {
        std::string val;
        for (const char * n : {"-ot", "--override-tensor"}) {
            const size_t l = strlen(n);
            if (a.v[i] == n && i + 1 < a.v.size()) {
                val = a.v[i + 1];
            } else if (a.v[i].size() > l && a.v[i].compare(0, l, n) == 0 && a.v[i][l] == '=') {
                val = a.v[i].substr(l + 1);
            }
        }
        size_t start = 0;
        while (start < val.size()) {
            size_t end = val.find(',', start);
            if (end == std::string::npos) {
                end = val.size();
            }
            const std::string item = val.substr(start, end - start);
            start = end + 1;
            const size_t eq = item.rfind('=');
            const std::string pat = eq == std::string::npos ? item : item.substr(0, eq);
            if (pat.empty()) {
                continue;
            }
            try {
                const std::regex re(pat);
                for (int il = 0; il < 256; ++il) {
                    for (const char * k : kinds) {
                        if (std::regex_search("blk." + std::to_string(il) + "." + k + ".weight", re)) {
                            return true;
                        }
                    }
                }
            } catch (const std::regex_error &) {
                return true;
            }
        }
    }
    return false;
}

struct tandem_plan {
    std::vector<std::string> add;                                  // flags appended to argv
    std::vector<std::pair<std::string, std::string>> env;          // environment set before the server starts
    std::vector<std::pair<std::string, std::string>> lines;        // what, why

    void flag(std::vector<std::string> f, const std::string & why) {
        std::string s;
        for (const auto & x : f) {
            s += (s.empty() ? "" : " ") + x;
            add.push_back(x);
        }
        lines.emplace_back(s, why);
    }
    void setenv_if_unset(const char * k, const char * val, const std::string & why) {
        if (getenv(k) != nullptr) {
            return;
        }
        for (const auto & e : env) {
            if (e.first == k) {
                return;     // the first rule wins
            }
        }
        env.emplace_back(k, val);
        lines.emplace_back(std::string(k) + "=" + val, why);
    }
    void note(const std::string & what, const std::string & why) { lines.emplace_back(what, why); }
};

static std::vector<std::string> shards(const std::string & path);

static uint64_t model_bytes(const std::string & path) {
    uint64_t sum = 0;
    for (const auto & f : shards(path)) {
        std::error_code ec;
        const auto n = fs::file_size(f, ec);
        sum += ec ? 0 : n;
    }
    return sum;
}

// the shards of a split model ("-00001-of-00003.gguf"), else the file itself
static std::vector<std::string> shards(const std::string & path) {
    static const std::regex re(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    std::vector<std::string> v;
    if (std::regex_match(path, m, re)) {
        const int n = atoi(m[3].str().c_str());
        for (int i = 1; i <= n; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "-%05d-of-%05d.gguf", i, n);
            v.push_back(m[1].str() + name);
        }
    } else {
        v.push_back(path);
    }
    return v;
}

struct gguf_head {
    bool        ok       = false;
    std::string arch;
    int64_t     experts  = 0;
    int64_t     n_embd   = 0;
    int64_t     nextn    = 0;      // <arch>.nextn_predict_layers: MTP layers
    int64_t     eagle3_target = 0; // eagle3.target_hidden_size
    bool        blk0     = false;  // has layer 0 (a full model, not a draft head)
    bool        any_blk0 = false;  // any tensor of layer 0
    uint64_t    ple_bytes = 0;     // the n-gram / per-layer word table: an input tensor, never placed in VRAM
};

static int64_t get_int(gguf_context * g, const std::string & key) {
    const int64_t k = gguf_find_key(g, key.c_str());
    if (k < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, k);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, k);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(g, k);
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(g, k);
        default:               return 0;
    }
}

// the header of a GGUF; with all_shards, tensors are looked for in every shard of a split model
static gguf_head read_head(const std::string & path, bool all_shards = false) {
    gguf_head h;
    const std::vector<std::string> files = all_shards ? shards(path) : std::vector<std::string>{ path };
    for (size_t f = 0; f < files.size(); ++f) {
        gguf_init_params p = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(files[f].c_str(), p);
        if (!g) {
            if (f == 0) {
                return h;
            }
            continue;
        }
        if (f == 0) {
            h.ok = true;
            const int64_t ka = gguf_find_key(g, "general.architecture");
            if (ka >= 0) {
                h.arch          = gguf_get_val_str(g, ka);
                h.experts       = get_int(g, h.arch + ".expert_count");
                h.n_embd        = get_int(g, h.arch + ".embedding_length");
                h.nextn         = get_int(g, h.arch + ".nextn_predict_layers");
                h.eagle3_target = get_int(g, "eagle3.target_hidden_size");
            }
        }
        if (const int64_t kt = gguf_find_tensor(g, "per_layer_token_embd.weight"); kt >= 0) {
            h.ple_bytes = gguf_get_tensor_size(g, kt);
        }
        h.blk0  = h.blk0  || gguf_find_tensor(g, "blk.0.attn_norm.weight") >= 0 || gguf_find_tensor(g, "blk.0.ffn_norm.weight") >= 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(g) && !h.any_blk0; ++i) {
            h.any_blk0 = strncmp(gguf_get_tensor_name(g, i), "blk.0.", 6) == 0;
        }
        gguf_free(g);
    }
    return h;
}

enum draft_kind { DRAFT_NONE, DRAFT_MTP, DRAFT_EAGLE3, DRAFT_OTHER };

// what a draft file is, from its contents: an MTP head (the model's architecture, MTP layers, no layer 0) or an EAGLE3 draft
// for a model of this width
static draft_kind classify_draft(const std::string & path, const gguf_head & model) {
    const gguf_head d = read_head(path);
    if (!d.ok) {
        return DRAFT_OTHER;
    }
    if (d.arch == "eagle3" && (d.eagle3_target == 0 || d.eagle3_target == model.n_embd)) {
        return DRAFT_EAGLE3;
    }
    if (d.arch == model.arch && d.nextn > 0 && !d.blk0) {
        return DRAFT_MTP;
    }
    return DRAFT_OTHER;
}

// physical CPU cores this process may run on (the launcher's rule uses physical cores)
static int physical_cores() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        // unique sibling sets: multi-die AMD parts repeat core_id across dies within one package (Threadripper 2970WX: 6
        // (package, core_id) pairs for 24 cores, issue #9); the pairs are the fallback
        std::set<std::string> sibs;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) {
                continue;
            }
            const std::string t = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            std::ifstream f1(t + "core_cpus_list");
            std::string l;
            if (f1 >> l) {
                sibs.insert(l);
                continue;
            }
            std::ifstream f2(t + "thread_siblings_list");
            if (f2 >> l) {
                sibs.insert(l);
            }
        }
        if (!sibs.empty()) {
            return (int) sibs.size();
        }
        std::set<std::pair<std::string, std::string>> cores;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) {
                continue;
            }
            const std::string t = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            std::ifstream fp(t + "physical_package_id"), fc(t + "core_id");
            std::string pk, co;
            if (fp >> pk && fc >> co) {
                cores.emplace(pk, co);
            }
        }
        if (!cores.empty()) {
            return (int) cores.size();
        }
    }
#endif
    const unsigned n = std::thread::hardware_concurrency();
    return n > 1 ? (int) n / 2 : 1;   // assume 2 threads per core
}

// RAM this process may use: physical RAM, or the cgroup v2 limit if lower (containers, systemd-run -p MemoryMax=)
static double ram_gib() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullTotalPhys / GiB : 0.0;
#else
    double ram = (double) sysconf(_SC_PHYS_PAGES) * (double) sysconf(_SC_PAGE_SIZE) / GiB;
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while (std::getline(cg, line)) {
        if (line.rfind("0::", 0) == 0) {
            std::ifstream mx("/sys/fs/cgroup" + line.substr(3) + "/memory.max");
            std::string v;
            if (mx >> v && v != "max") {
                ram = std::min(ram, atof(v.c_str()) / GiB);
            }
        }
    }
    return ram;
#endif
}

// Qwen4-35B-A3B GGUFs carry their own MTP layer. Uploads from 2026-12-09 on (unsloth UD-*, ISTA-DASLab GSQ-RCO) have Qwen's
// updated (2026-12-07) MTP weights; earlier downloads have the old ones, whose drafts are ~16-18% slower. Told apart by the
// fingerprint below (the same value as tandem-run.py's registry)
static const char * QWEN4_MTP_STALE = "f102b983229b5157";

// fingerprint of a model's own MTP layer: FNV-1a 64 (hex) of its nextn.enorm weight (F32, never quantized), looked for in
// every shard; "" without one
static std::string mtp_fingerprint(const std::string & model) {
    static const std::string suffix = "nextn.enorm.weight";
    for (const auto & f : shards(model)) {
        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(f.c_str(), gp);
        if (!g) {
            continue;
        }
        std::string out;
        bool found = false;
        for (int64_t i = 0; i < gguf_get_n_tensors(g) && !found; ++i) {
            const std::string n = gguf_get_tensor_name(g, i);
            if (n.size() < suffix.size() || n.compare(n.size() - suffix.size(), suffix.size(), suffix) != 0) {
                continue;
            }
            found = true;
            const size_t sz = gguf_get_tensor_size(g, i);
            if (gguf_get_tensor_type(g, i) != GGML_TYPE_F32 || sz > ((size_t) 4 << 20)) {
                break;
            }
            std::ifstream in(f, std::ios::binary);
            in.seekg((std::streamoff) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i)));
            std::vector<char> b(sz);
            if (in.read(b.data(), (std::streamsize) sz)) {
                uint64_t h = 0xcbf29ce484222325ull;
                for (const char c : b) {
                    h = (h ^ (uint8_t) c) * 0x100000001b3ull;
                }
                char hex[17];
                snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) h);
                out = hex;
            }
        }
        gguf_free(g);
        if (found) {
            return out;
        }
    }
    return "";
}

// a draft next to the model: a GGUF that is an MTP head for it or an EAGLE3 draft for it (by contents, any file name), looked
// for in the model's folder, then its MTP/ subfolder, then a sibling MTP/ folder (unsloth's layout: UD-Q4_K_XL/ next to
// MTP/); the first folder with exactly one wins. A folder with several stops the search; n_found is how many it held.
static std::string find_draft(const std::string & model, const gguf_head & mh, draft_kind & kind, int & n_found) {
    n_found = 0;
    kind = DRAFT_NONE;
    const std::vector<std::string> own = shards(model);
    const fs::path dir = fs::path(model).parent_path();
    for (const fs::path & d : { dir, dir / "MTP", dir.parent_path() / "MTP" }) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) {
            continue;
        }
        std::string found;
        draft_kind fk = DRAFT_NONE;
        int n = 0;
        for (const auto & e : fs::directory_iterator(d, ec)) {
            if (e.path().extension() != ".gguf" || !fs::is_regular_file(e.path(), ec)) {
                continue;
            }
            bool is_own = false;
            for (const auto & o : own) {
                is_own = is_own || fs::equivalent(e.path(), o, ec);
            }
            if (is_own) {
                continue;
            }
            const draft_kind k = classify_draft(e.path().string(), mh);
            if (k == DRAFT_MTP || k == DRAFT_EAGLE3) {
                n++;
                found = e.path().string();
                fk = k;
            }
        }
        if (n > 0) {
            n_found = n;
            if (n == 1) {
                kind = fk;
                return found;
            }
            return "";
        }
    }
    return "";
}

static tandem_plan make_plan(const tandem_args & a) {
    tandem_plan p;
    const std::string model = a.value({"-m", "--model"});
    if (model.empty()) {
        p.note("(no defaults)", "no local model file (-m); tandem-server only adds defaults for a model it can read");
        return p;
    }
    const gguf_head h = read_head(model, /*all_shards =*/ true);
    const double size = model_bytes(model) / GiB;
    if (!h.ok || size <= 0) {
        p.note("(no defaults)", "could not read " + model);
        return p;
    }
    if (h.nextn > 0 && !h.any_blk0 && shards(model).size() == 1) {
        fprintf(stderr, "tandem-server: %s is a draft head (MTP layer only), not a whole model: give the model with -m and this file with -md\n", model.c_str());
        exit(1);
    }
    const bool is_moe = h.experts > 1;

    ggml_backend_load_all();
    double vram = 0.0;
    std::string gpu_name;
    int n_gpu = 0;
    int gpu_cc = 0;   // NVIDIA: 700 = Volta; 0: other
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        vram += total / GiB;
        if (n_gpu++ == 0) {
            gpu_name = ggml_backend_dev_name(dev);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto fcc = strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 ?
                (int (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buft_cc") : nullptr;
            gpu_cc = fcc ? fcc(ggml_backend_dev_buffer_type(dev)) : 0;
        }
    }
    // tests: plan for another machine (TANDEM_ASSUME_VRAM_GIB, _RAM_GIB, _CORES), like tandem-run.py's --assume-*
    if (getenv("TANDEM_ASSUME_VRAM_GIB")) {
        vram = atof(getenv("TANDEM_ASSUME_VRAM_GIB"));
        n_gpu = std::max(n_gpu, 1);
        gpu_name = gpu_name.empty() ? "CUDA0" : gpu_name;
    }
    const double ram = getenv("TANDEM_ASSUME_RAM_GIB") ? atof(getenv("TANDEM_ASSUME_RAM_GIB")) : ram_gib();
    const int cores = getenv("TANDEM_ASSUME_CORES") ? atoi(getenv("TANDEM_ASSUME_CORES")) : llama_moe_cpu_limit(physical_cores());
    // Qwen4-35B-A3B by its shape (Qwen3.8 has the same architecture and n-gram table, but 512 experts and width 2560): the
    // launcher's Qwen4 rules were measured on it
    const bool qwen4 = h.arch == "qwen4exp" && h.experts == 256 && h.n_embd == 2048;

    char buf[512];
    snprintf(buf, sizeof(buf), "%s, %s%.1f GiB, %d GPU(s) %.1f GiB, RAM %.1f GiB, %d cores", model.c_str(),
        is_moe ? ("MoE " + std::to_string(h.experts) + " experts, ").c_str() : "", size, n_gpu, vram, ram, cores);
    p.note("model / hardware", buf);
    if (n_gpu == 0) {
        p.note("(no defaults)", "no GPU found: tandem.cpp's defaults are for a GPU with experts in RAM");
        return p;
    }
    if (!is_moe) {
        p.note("(no defaults)", "not a MoE model: tandem.cpp only changes how experts are placed");
        return p;
    }

    // a CPU limit (systemd CPUQuota=, docker --cpus): llama.cpp counts the CPUs, and its busy threads use the limit up (issue #15)
    if (!getenv("TANDEM_ASSUME_CORES") && cores < physical_cores() && !a.has({"-t", "--threads"})) {
        snprintf(buf, sizeof(buf), "this process may use %d cores' worth of CPU time (cgroup limit)", cores);
        p.flag({"-t", std::to_string(cores)}, buf);
    }

    // speculative decoding: a draft the user gave (-md), or an MTP head / EAGLE3 draft found next to the model
    std::string head = a.value({"-md", "--model-draft", "--spec-draft-model"});
    const bool head_given = !head.empty();
    const bool spec_given = a.has({"--spec-type"});
    draft_kind kind = DRAFT_NONE;
    int n_heads = 0;
    if (head_given) {
        kind = classify_draft(head, h);
    } else if (!spec_given) {
        head = find_draft(model, h, kind, n_heads);
    }
    // Qwen4's own MTP layer: only when no head was found next to the model. The separate head drafts faster in tandem.cpp
    // (Qwen4-35B, pcbox: 221 vs 169 tok/s on 16 GB, 112 vs 69 on 8 GB, same weights both sides, NOTES 2026-12-18)
    // Qwen4 on a 6 GB card (5.5-7.5 GiB: laptops report under 6.0) drafts only up to -c 32768: the head won at 16k-20k
    // (GTX 1070 held to 6 GB: 41.7 vs 31.7 tok/s; GTX 1060 6 GB: 25.1 vs 21.7) and lost at 36k-64k, where it and the KV left
    // no VRAM for the expert cache (6 GB + 24 GB RAM, -c 65536, llama-benchy tg512 @ d32768: 37.2 vs 85.0, NOTES 2026-12-18).
    // Under 5.5 GiB (4 GB cards) no drafts (52.7 vs 48.2 tok/s without, NOTES 2026-12-07). The launcher measures on vs off
    const int ctx_req = a.has({"-c", "--ctx-size"}) ? atoi(a.value({"-c", "--ctx-size"}).c_str()) : 16384;
    const bool draft_ok = !qwen4 || vram >= 7.5 || (vram >= 5.5 && ctx_req > 0 && ctx_req <= 32768);
    bool own_mtp = false;
    if (qwen4 && draft_ok && h.nextn > 0 && !head_given && !spec_given && kind != DRAFT_MTP && n_heads == 0) {   // small cards: no drafts (below); several heads: -md picks
        const bool stale = mtp_fingerprint(model) == QWEN4_MTP_STALE;
        p.note("(no MTP head found)", std::string("drafting with the model's own MTP layer") +
               (stale ? ", which has the weights from before Qwen's 2026-12-07 update" : "") +
               "; unsloth's MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf next to the model drafts faster (~1.3x on 16 GB, ~1.6x on 8 GB)");
        head.clear();
        kind = DRAFT_MTP;
        own_mtp = true;
    }
    // a found head is left out where drafts do not pay (draft_ok above). A head given with -md is used (under 5.5 GiB with
    // its experts in RAM and a 32k draft vocabulary)
    const bool small_card = qwen4 && vram < 5.5;
    bool small_skip = false;
    if (!draft_ok && kind == DRAFT_MTP && !head_given) {
        head.clear();
        kind = DRAFT_NONE;
        small_skip = true;
    }
    const double head_gib = head.empty() ? 0.0 : model_bytes(head) / GiB;

    if (!a.has({"-ngl", "--gpu-layers", "--n-gpu-layers"})) {
        p.flag({"-ngl", "99"}, "all layers on the GPU; the expert cache does the placement");
    }
    if (!a.has({"-bs", "--backend-sampling", "--no-backend-sampling"}) && getenv("LLAMA_ARG_BACKEND_SAMPLING") == nullptr) {
        // without it the host copies the full logits (~1 MB) every token and samples on the CPU while the GPU idles:
        // 6 GB card, Qwen4-35B no draft, tg 71.5 -> 73.8 tok/s (NOTES 2026-12-20)
        p.flag({"-bs"}, "sample on the GPU: no logits copy and CPU sampling per token (+3% decode); --no-backend-sampling to turn off");
    }
    const bool small = small_card;
    // 6 GB NVIDIA cards (Volta and newer) with RAM for the whole model: prompts layer by layer instead of 256-token batches. 5060 Ti held to
    // 6 GB, UD-Q4_K_XL + head, 16k first token 61 -> 12 s, decode 69 -> 67 tok/s (NOTES 2026-12-24). A GTX 1070 lost 18% decode.
    // TANDEM_PROMPT6=0: off
    // Less RAM than the model + 12 GiB: the same with the experts copied from the file's pages (24 GB)
    // or read from the SSD (16 GB): 16k first token 61 -> 13 s and 69 -> 10 s, decode the same (NOTES 2026-12-25)
    const char * p6 = getenv("TANDEM_PROMPT6");
    const bool prompt6 = qwen4 && !small && vram < 6.5 && n_gpu == 1 && gpu_cc >= 700 && !(p6 && atoi(p6) == 0) &&
        !a.has({"-b", "--batch-size", "-ub", "--ubatch-size", "-lm", "--load-mode", "-otd", "--override-tensor-draft", "--spec-draft-override-tensor"});
    int ctx = atoi(a.value({"-c", "--ctx-size"}).c_str());
    if (!a.has({"-c", "--ctx-size"})) {
        if (small) {
            ctx = 8192;
            snprintf(buf, sizeof(buf), "context 8192 on a %.0f GiB card: at 20k the KV leaves no VRAM for the expert cache", vram);
            p.flag({"-c", "8192"}, buf);
        } else {
            ctx = 16384;
            p.flag({"-c", "16384"}, "context (llama-server's default is the model's full training context; set -c for more)");
        }
    }
    if (small && !a.has({"-ub", "--ubatch-size"})) {
        snprintf(buf, sizeof(buf), "%.0f GiB card: the 512-token prompt batch needs ~1 GiB of compute buffer, 256 ~0.1 GiB", vram);
        p.flag({"-ub", "256"}, buf);
    } else if (prompt6) {
        p.note("(no -ub 256)", "6 GiB card: long prompts run layer by layer, in 1024-token batches in memory lent by the expert cache");
        p.setenv_if_unset("LLAMA_LM_UBATCH", "1024", "prompt batch size of the layer-by-layer prompts");
        p.setenv_if_unset("LLAMA_MOE_STREAM_BUFS", "1", "one staged layer at a time");
        p.setenv_if_unset("LLAMA_LM_MIN_TOKENS", "1200", "shorter prompts: 256-token batches with only the experts they use");
        p.setenv_if_unset("LLAMA_MOE_LEND_SLACK_MIB", "256", "headroom for 1024-token prompt batches");
        if (ram < size + 12) {
            p.setenv_if_unset("LLAMA_KV_ONDEMAND", "1", "the context's memory serves the expert cache until it is needed");
            p.setenv_if_unset("LLAMA_LM_CARRY_VRAM_MIB", "2000", "states between layers stay in VRAM where they fit");
            p.setenv_if_unset("LLAMA_LM_ASYNC_CARRY", "1", "(same)");
            p.setenv_if_unset("LLAMA_LM_INPUT_CACHE_MIB", "512", "a prompt's inputs are sent once");
            if (!a.has({"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"})) {
                p.flag({"-ctxcp", "4"}, "4 saved context states of ~70 MiB instead of 32: the RAM is full");
            }
            p.setenv_if_unset("LLAMA_MOE_ARENA_RESERVE_MIB", "5120", "RAM left free beside the experts: less, and the system stalls for seconds");
            p.setenv_if_unset("LLAMA_MOE_STREAM_MAPPED", "1", "whole layers are sent from the file's pages in RAM");
        }
    } else if (qwen4 && vram < 6.5 && !a.has({"-ub", "--ubatch-size"})) {
        // 6 GB cards report 6.0 GiB, so they miss the small-card rule; with 512-token batches a 16k prompt ran out of memory at
        // any context (GTX 1070 held to 6 GB: 16k, 24k, 32k; 64k already at start), 256 is fine (NOTES 2026-12-17)
        snprintf(buf, sizeof(buf), "%.0f GiB card: with 512-token prompt batches a 16k prompt runs out of memory", vram);
        p.flag({"-ub", "256"}, buf);
    }
    const double kv = 0.7 * (ctx > 0 ? ctx : 16384) / 16384.0;
    // the n-gram table (Qwen4-35B: 10.7 of 33.8 GiB) stays in RAM on every card. Counted as VRAM, a 5090 got the expert cache
    // although all experts fit: 219 instead of 251 tok/s without drafts, 380 instead of 514 with 4 (NOTES 2026-12-26)
    const double vsize = size - h.ple_bytes / GiB;
    const bool placed = a.has({"-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe", "--moe-cache-mib"}) || ot_places_experts(a);
    if (placed) {
        p.note("(experts placed by your flags)", "-cmoe / -ncmoe / --moe-cache-mib or an -ot on expert tensors given: no expert-cache default");
    } else if (vsize + head_gib + kv + 2 < vram) {
        snprintf(buf, sizeof(buf), "%.0f GiB of weights for the GPU fit in %.0f GiB of VRAM: no expert cache needed", vsize, vram);
        p.note("(no -cmoe)", buf);
        if (qwen4 && n_gpu == 1 && gpu_cc >= 700 && vsize + head_gib + kv + 3 < vram && !a.has({"-ub", "--ubatch-size", "-b", "--batch-size"}) &&
            getenv("LLAMA_ARG_UBATCH") == nullptr && getenv("LLAMA_ARG_BATCH") == nullptr) {
            // 5090, 16k prompt: 1.62 -> 1.17 s, 27k 2.80 -> 2.06 s, +820 MiB; 4096 is no faster (2026-12-26)
            p.flag({"-ub", "2048"}, "prompts in batches of 2048 tokens: 28% faster than 512, for ~0.8 GiB of VRAM");
        }
    } else {
        p.flag({"-cmoe", "--moe-cache-mib", "auto"}, "experts stay in RAM; leftover VRAM becomes the expert cache");
    }
    if (!a.has({"-np", "--parallel"})) {
        p.flag({"-np", "1"}, "one conversation (the default opens 4 slots sharing the context)");
    }
    if (!a.has({"-lm", "--load-mode"})) {
        if (ram >= size + 12) {
            snprintf(buf, sizeof(buf), "RAM %.0f GiB >= model %.0f + 12 GiB: read the weights into RAM", ram, size);
            p.flag({"-lm", "none"}, buf);
        } else {
            snprintf(buf, sizeof(buf), "RAM %.0f GiB < model %.0f + 12 GiB: the file stays mapped", ram, size);
            p.note("(no -lm none)", buf);
        }
    }
    if (!a.has({"-cram", "--cache-ram"}) && ram < size + 8) {
        snprintf(buf, sizeof(buf), "RAM %.0f GiB < model %.0f + 8 GiB: the 8 GiB prompt cache would push experts out of RAM", ram, size);
        p.flag({"--cache-ram", "0"}, buf);
    }

    // the draft's flags (unless --spec-type says how to use it), as tandem-run.py sets them
    auto add_md = [&](const char * type, const std::string & why_found) {
        if (head_given) {
            p.flag({"--spec-type", type}, std::string("-md given: ") + why_found);
        } else if (own_mtp) {
            p.flag({"--spec-type", type}, why_found + ": the model's own MTP layer (no separate head)");
        } else {
            p.flag({"--spec-type", type, "-md", head}, why_found + " (found next to the model)");
        }
    };
    if (qwen4 && gpu_cc >= 700) {
        // only acts where the GPU waits for the CPU's experts inside the graph (zero-split decode). 5070 Ti / 5060 Ti held to 8 GB +4.4% / +4.1%,
        // 5060 Ti at 6 GB +3.9%, 5070 Ti 16 GB neutral (2026-12-25)
        p.setenv_if_unset("GGML_CUDA_L2_WARM", "-1", "the GPU loads the next layer's weights into its cache while it waits for the CPU");
        if (n_gpu == 1 && vram > 8.5) {
            // up to 8 GB the wait for the CPU hides the gain, and it costs up to ~50 MiB
            p.setenv_if_unset("GGML_CUDA_SHEXP_STREAM", "1", "each layer's shared expert runs beside its other experts");
            // no drafts +3.5..6% on a 5090, 5070 Ti and 5060 Ti; -1: off by itself below 32 MB of L2 (2026-12-26)
            p.setenv_if_unset("GGML_CUDA_SIDE_WARM", "-1", "the GPU reads the next weights into its cache while small jobs run");
        }
    }
    if (kind == DRAFT_MTP && !spec_given) {
        // the launcher's own placement, also when the user spelled it out
        const bool cache_auto = !placed || (a.value({"--moe-cache-mib"}) == "auto" && !a.has({"-ncmoe", "--n-cpu-moe"}) && !ot_places_experts(a));
        const char * zs = getenv("LLAMA_MOE_ZERO_SPLIT");
        // cards up to 8 GB in zero-split decode (NVIDIA Volta or newer, RAM for the whole model) with the separate head
        const bool zs_small = qwen4 && !small && !own_mtp && cache_auto && vram < 8.5 && n_gpu == 1 && gpu_cc >= 700 && ram >= size + 12 &&
            !(zs && atoi(zs) == 0);
        // the 6 GB plan's shared expert cache on 8 GB too: UD-Q4_K_XL, 5070 Ti held to 8 GB 123 -> 127 tok/s, 5060 Ti 107 -> 109, first token of
        // a 16k prompt +0.15 / +0.2 s, of a 45k one 15.8 -> 12.8 s / 32.5 -> 25.5 s (2026-12-26). TANDEM_SHARE8=0: off
        const char * s8 = getenv("TANDEM_SHARE8");
        const bool share8 = zs_small && !prompt6 && h.nextn > 0 && !(s8 && atoi(s8) == 0) &&
            !a.has({"-ub", "--ubatch-size", "-otd", "--override-tensor-draft", "--spec-draft-override-tensor"}) &&
            !(getenv("LLAMA_MTP_GRAFT") && atoi(getenv("LLAMA_MTP_GRAFT")) == 0);
        if (small) {
            p.setenv_if_unset("LLAMA_MTP_DRAFT_VOCAB", "32000", "the MTP head drafts from the 32k most common tokens (less VRAM on a small card)");
            snprintf(buf, sizeof(buf), "MTP head (a %.0f GiB card may not have room for it: on 4 GB the Q8_0 head ran out of memory, a Q4_0 head ran 48.2 vs 52.7 tok/s without; drop -md if it fails or is slower)", vram);
            add_md("draft-mtp", buf);
            if (!a.has({"-otd", "--override-tensor-draft", "--spec-draft-override-tensor"})) {
                p.flag({"-otd", "_exps=CPU"}, "the head's experts in RAM: the card has no room for them");
            }
        } else {
            p.setenv_if_unset("LLAMA_MTP_DRAFT_VOCAB", "100000", "the MTP head drafts from the 100k most common tokens (cheaper output matmul)");
            add_md("draft-mtp", "MTP head");
            if (prompt6 || share8) {
                p.setenv_if_unset("LLAMA_MTP_SHARE_CACHE", "1", "the draft layer's experts go through the expert cache: ~430 MiB more of it");
                p.setenv_if_unset("LLAMA_MTP_EXPS_GPU", "0", "(same)");
                p.setenv_if_unset("LLAMA_MOE_DRAFT_EXTRA_MIB", "384", "(same)");
                p.setenv_if_unset("LLAMA_MTP_UBATCH", "256", "the draft's own batches stay small");
                p.setenv_if_unset("LLAMA_MTP_UBATCH_LENT", "1024", "but not while a prompt has the cache's memory");
                p.setenv_if_unset("LLAMA_MTP_STREAM_ONCE", "1", "and its layer is sent once per prompt");
                const char * gr = getenv("LLAMA_MTP_GRAFT");
                if (!own_mtp && h.nextn > 0 && !(gr && atoi(gr) == 0)) {
                    // a second model's experts never reach the cache (it is sized before the head loads): they ran on the CPU,
                    // 2.1 ms per draft instead of 0.9 (5070 Ti held to 6 GB: 78 -> 92 tok/s, 5060 Ti 74 -> 82, 2026-12-24)
                    p.setenv_if_unset("LLAMA_MTP_GRAFT", "1", "the head replaces the model's own MTP layer, to share its expert cache");
                } else if (!own_mtp) {
                    p.flag({"-otd", "_exps=CPU"}, "the head's experts in RAM: the card has no room for them");
                }
            } else if (qwen4) {
                // 5070 Ti, 16k prompt: the head's pass over it 119 -> 106 ms. Without room, or with nothing lent: its own ubatch
                p.setenv_if_unset("LLAMA_MTP_UBATCH_LENT", "2048", "the head reads a long prompt in larger batches, in memory the cache lends");
            }
        }
        if (share8 && a.has({"--spec-draft-n-max"})) {
            const int n = std::max(6, atoi(a.value({"--spec-draft-n-max"}).c_str()) + 2);
            p.setenv_if_unset("LLAMA_MOE_POOL_MIN_TOK", std::to_string(n).c_str(), "the draft layer's cache holds a catch-up batch's experts");
        }
        if (!a.has({"--spec-draft-sampling"})) {
            p.flag({"--spec-draft-sampling", "probabilistic"}, "drafts sampled like the model, so sampled output stays exact");
        }
        // the draft count follows the head's confidence on those cards. UD-Q4_K_XL at 8 GB: 5070 Ti 118 -> 126 tok/s; 6 GB: 5070 Ti 89 -> 96, 5060 Ti 80 -> 86; 16 GB: even; a
        // GTX 1070 lost 10% (2026-12-26). TANDEM_VAR_DRAFT=0: off
        const char * vd = getenv("TANDEM_VAR_DRAFT");
        const bool var_draft = zs_small && !(vd && atoi(vd) == 0) && !a.has({"--spec-draft-n-max"});
        // the same drafting on 8 GB cards with too little RAM for zero-split decode, and there more of the RAM for experts: 4 saved context states of
        // ~70 MiB instead of 32, so 2.5 GiB of reserve do (least free RAM in long chats 510-610 MB, before 730-810). 5070 Ti held to 8 GB, 16 GB of
        // RAM: 88.8 -> 101 tok/s, long chats 87 -> 95 (2 runs each, 2026-12-28). Linux only: no such RAM management elsewhere. TANDEM_LOWRAM8=0: off
#if defined(__linux__)
        const char * lr = getenv("TANDEM_LOWRAM8");
        const bool lowram8 = !(lr && atoi(lr) == 0) && qwen4 && !small && !own_mtp && cache_auto && vram >= 6.5 && vram < 8.5 && n_gpu == 1 && gpu_cc >= 700 &&
            ram < size + 12 && !(vd && atoi(vd) == 0) && !a.has({"--spec-draft-n-max"});
#else
        const bool lowram8 = false;
#endif
        if (lowram8) {
            p.flag({"--spec-draft-n-max", "4"}, "up to 4 drafts, fewer when the head is unsure:");
            p.setenv_if_unset("LLAMA_MTP_CUM", "0.60", "draft on while the chance that all drafts hold is at least 60%");
            p.setenv_if_unset("LLAMA_MOE_DRAFT_CUT", "0", "(no fixed cut of the draft count)");
            if (ram < 24 && !a.has({"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"})) {
                p.flag({"-ctxcp", "4"}, "4 saved context states of ~70 MiB instead of 32: the RAM is full");
                p.setenv_if_unset("LLAMA_MOE_ARENA_RESERVE_MIB", "2560", "so more of the RAM can hold experts");
            }
        } else if (var_draft) {
            p.flag({"--spec-draft-n-max", "4"}, "up to 4 drafts, fewer when the head is unsure:");
            p.setenv_if_unset("LLAMA_MTP_CUM", "0.60", "draft on while the chance that all drafts hold is at least 60%");
            p.setenv_if_unset("LLAMA_MOE_DRAFT_CUT", "0", "(no fixed cut of the draft count)");
            p.setenv_if_unset("LLAMA_SRV_KEEP_SAMPLER", "1", "requests with the same sampling settings keep the prepared graphs");
            p.setenv_if_unset("LLAMA_KV_N_PAD", "2048", "a growing chat changes the graphs every 2048 tokens instead of 256");
            p.setenv_if_unset("LLAMA_MOE_POOL_MIN_TOK", "6", "the draft layer's cache holds a catch-up batch's experts");
        } else if (!(vd && atoi(vd) == 0) && qwen4 && !small && !own_mtp && vram > 8.5 && n_gpu == 1 && gpu_cc >= 700 && !a.has({"--spec-draft-n-max"})) {
            // the same above 8 GB, TANDEM_VAR_DRAFT=0: off. W1 n=20, 3 fixed drafts -> this, greedy: 5090 590 -> 626 tok/s, 5070 Ti 304 -> 318, 5060 Ti
            // 190 -> 202; sampled (T 1.0, n=40-50): 586 -> 580, 310 -> 305. Thresholds 0.45 / 0.60 greedy: 5090 614 / 589, 5070 Ti 319 / 305,
            // 5060 Ti 197 / 188 (2026-12-26)
            p.flag({"--spec-draft-n-max", "4"}, "up to 4 drafts, fewer when the head is unsure:");
            p.setenv_if_unset("LLAMA_MTP_CUM", "0.30", "draft on while the chance that all drafts hold is at least 30%");
            p.setenv_if_unset("LLAMA_MOE_DRAFT_CUT", "0", "(no fixed cut of the draft count)");
            p.setenv_if_unset("LLAMA_SRV_KEEP_SAMPLER", "1", "requests with the same sampling settings keep the prepared graphs");
            p.setenv_if_unset("LLAMA_KV_N_PAD", "2048", "a growing chat changes the graphs every 2048 tokens instead of 256");
        } else if (!a.has({"--spec-draft-n-max"})) {
            if (qwen4) {
                p.flag({"--spec-draft-n-max", "3"}, "3 drafts");
            } else if (vram <= 24.5 || cores <= 10) {
                p.flag({"--spec-draft-n-max", "3"}, "3 drafts: cards <= 24 GB or CPUs <= 10 cores");
            } else {
                p.flag({"--spec-draft-n-max", "4"}, "4 drafts: card > 24 GB and more than 10 cores");
            }
        }
        if (qwen4 && !own_mtp && n_gpu == 1 && gpu_cc >= 700 && !(vd && atoi(vd) == 0)) {
            // also with a draft count of the user's own. Without them each request reserves again and rebuilds its graphs: 5090 582 -> 634 tok/s, 5070 Ti
            // 308 -> 327, first token of a 100-token prompt 172 -> 153 ms (n=40, 2026-12-27)
            p.setenv_if_unset("LLAMA_SRV_KEEP_SAMPLER", "1", "requests with the same sampling settings keep the prepared graphs");
            p.setenv_if_unset("LLAMA_KV_N_PAD", "2048", "a growing chat changes the graphs every 2048 tokens instead of 256");
        }
        if (qwen4) {
            p.setenv_if_unset("LLAMA_MOE_DRAFT_CUT", "auto", "one draft less when the expert cache holds < 50% of the experts");
            p.setenv_if_unset("LLAMA_MOE_VRAM_FREQ", "auto", "evict by use count when the experts outside VRAM exceed half the RAM");
        }
        if (qwen4 && vram < 8.5) {
            // 5070 Ti held to 8 GB, 3 drafts: 111 -> 121 tok/s; whole (16 GB): no gain at n=40 (2026-12-25)
            p.note("(token embedding in RAM)", "its VRAM does more as expert cache on a card up to 8 GiB");
        } else if (!a.has({"-ot", "--override-tensor"})) {
            p.flag({"-ot", "^token_embd\\.weight=" + gpu_name}, "keep the token embedding on the GPU");
        }
    } else if (kind == DRAFT_EAGLE3 && !spec_given) {
        if (cores >= 10 || head_given) {
            if (cores >= 10) {
                snprintf(buf, sizeof(buf), "EAGLE3 draft: %d cores >= 10, so it pays off", cores);
            } else {
                snprintf(buf, sizeof(buf), "EAGLE3 draft (only %d cores: usually slower below 10; drop -md to compare)", cores);
            }
            add_md("draft-eagle3", buf);
            if (!a.has({"--spec-draft-n-max"})) {
                if (vram <= 24.5) {
                    p.flag({"--spec-draft-n-max", "3"}, "3 drafts on cards <= 24 GB");
                } else {
                    p.flag({"--spec-draft-n-max", "4"}, "4 drafts");
                }
            }
        } else {
            snprintf(buf, sizeof(buf), "EAGLE3 draft found, not used: only %d cores, it makes verification cost more CPU than it saves (-md to use it)", cores);
            p.note("(no EAGLE3)", buf);
        }
    } else if (head_given && !spec_given) {
        p.note("(draft not recognised)", head + " is not an MTP head or EAGLE3 draft for this model: give --spec-type yourself");
    } else if (small_skip) {
        snprintf(buf, sizeof(buf), vram < 5.5 ? "%.0f GiB card: the head's VRAM is worth more as expert cache; -md to try it"
                                                 : "%.0f GiB card above -c 32768: the head and the KV leave no VRAM for the expert cache (64k: 37 vs 85 tok/s without); -md to try it", vram);
        p.note("(no MTP head)", buf);
    } else if (!spec_given) {
        if (n_heads > 1) {
            snprintf(buf, sizeof(buf), "%d draft GGUFs in one folder: give the one you want with -md", n_heads);
            p.note("(no draft)", buf);
        } else {
            p.note("(no draft)", "an MTP head or EAGLE3 draft (-md file.gguf) usually adds 15-30% decode or more; tandem-run.py downloads them");
        }
    }
    const bool no_draft = spec_given ? a.value({"--spec-type"}) == "none" : (kind != DRAFT_MTP || small_skip);
    if (qwen4 && no_draft && n_gpu == 1 && gpu_cc >= 700) {
        // without them each request prepares its graphs again, and the free VRAM shrinks: 8 GB, 40 questions: 291 -> 3 MiB, with them 97 (2026-12-27)
        p.setenv_if_unset("LLAMA_SRV_KEEP_SAMPLER", "1", "requests with the same sampling settings keep the prepared graphs");
        p.setenv_if_unset("LLAMA_KV_N_PAD", "2048", "a growing chat changes the graphs every 2048 tokens instead of 256");
    }
    return p;
}

int main(int argc, char ** argv) {
    tandem_args a;
    bool plan_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--tandem-plan") == 0) {
            plan_only = true;
            continue;
        }
        a.v.emplace_back(argv[i]);
    }
    const bool off = getenv("TANDEM_NO_DEFAULTS") && atoi(getenv("TANDEM_NO_DEFAULTS")) != 0;
    const bool help = a.has({"-h", "--help", "--version", "--usage", "--completion-bash"});

    tandem_plan p;
    if (!off && !help) {
        p = make_plan(a);
        fprintf(stderr, "tandem-server: defaults (only those you did not set; TANDEM_NO_DEFAULTS=1 for none, llama-server for llama.cpp's):\n");
        for (const auto & [what, why] : p.lines) {
            fprintf(stderr, "  %-44s %s\n", what.c_str(), why.c_str());
        }
    }
    if (plan_only) {
        std::string cmd = "tandem-server";
        for (const auto & x : a.v) { cmd += " " + x; }
        for (const auto & x : p.add) { cmd += " " + x; }
        fprintf(stderr, "  same as: ");
        for (const auto & [k, v] : p.env) { fprintf(stderr, "%s=%s ", k.c_str(), v.c_str()); }
        fprintf(stderr, "llama-server%s\n", cmd.substr(strlen("tandem-server")).c_str());
        return 0;
    }
    for (const auto & [k, v] : p.env) {
#if defined(_WIN32)
        _putenv_s(k.c_str(), v.c_str());
#else
        setenv(k.c_str(), v.c_str(), 0);
#endif
    }
    std::vector<std::string> all;
    all.emplace_back(argv[0]);
    for (const auto & x : a.v) { all.push_back(x); }
    for (const auto & x : p.add) { all.push_back(x); }
    std::vector<char *> av;
    for (auto & s : all) { av.push_back(s.data()); }
    av.push_back(nullptr);
    return llama_server((int) all.size(), av.data());
}
