#include <unordered_set>
#include <array>
#include "llama-moe-cache.h"
#include "llama-mmap.h"
#include "llama-moe-iq.h"
#include "llama-moe-kq.h"
#include "llama-graph.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "models/models.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <deque>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <ctime>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#endif

// spin waits for worker threads and copy streams: log once if one lasts over 30 s, so a lost wake-up or a job that never
// runs shows which wait it is (a hang on cfl1, 2026-12-15: main thread at 100% CPU, every other thread asleep, GPU idle).
// The clock is read every 1024 turns; a normal wait costs one counter increment per turn.
struct lc_spin_watch {
    const char * what; int line; uint32_t n = 0; int64_t t0 = 0; bool warned = false;
    lc_spin_watch(const char * what, int line) : what(what), line(line) {}
    void tick() {
        if ((++n & 1023) != 0) return;
        const int64_t t = ggml_time_us();
        if (t0 == 0) { t0 = t; return; }
        if (!warned && t - t0 > 30000000) {
            warned = true;
            LLAMA_LOG_WARN("llama-moe-cache.cpp:%d: spin wait still waiting after 30 s: while (%s)\n", line, what);
        }
    }
    ~lc_spin_watch() {
        if (warned) LLAMA_LOG_WARN("llama-moe-cache.cpp:%d: spin wait ended after %.1f s\n", line, (ggml_time_us() - t0) / 1e6);
    }
};
#define LC_SPIN_WHILE(cond) do { lc_spin_watch lc_sw_(#cond, __LINE__); while (cond) { lc_sw_.tick(); } } while (0)
#ifdef __linux__
#include <pthread.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define LLAMA_MOE_Q2_X86 1
// LLAMA_MOE_CPU_INIT / LLAMA_MOE_CPU_HAS: llama-moe-iq.h
#endif

// physical cores among the CPUs in this process's affinity mask: distinct core_cpus_list (SMT siblings) on Linux;
// hardware threads / 2 elsewhere or if the topology cannot be read
static int moe_physical_cores() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        std::set<std::string> cores;
        bool ok = true;
        for (int c = 0; c < CPU_SETSIZE && ok; ++c) {
            if (!CPU_ISSET(c, &set)) {
                continue;
            }
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/core_cpus_list");
            if (!f) {
                f.open("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            }
            std::string l;
            ok = f && std::getline(f, l) && !l.empty();
            cores.insert(l);
        }
        if (ok && !cores.empty()) {
            return (int) cores.size();
        }
    }
#endif
    return std::max(1, (int) std::thread::hardware_concurrency()/2);
}

// hybrid mode, Q2_0 experts: a faster dot product than ggml's for one Q2_0 row against Q8_0 activations. The activations are
// permuted once (per token, or per pair for the down projection) into the weights' bit-plane order: byte b of a 64-weight block
// holds weights 4b+k at bits 2k, so plane k of the 16 bytes is (q >> 2k) & 3 and needs no shuffle. Same integer products and the
// same scales as ggml's kernel, only the float summation order differs.
namespace {
struct q2_block { ggml_fp16_t d; uint8_t qs[16]; };
struct q8_block { ggml_fp16_t d; int8_t  qs[32]; };
static_assert(sizeof(q2_block) == 18 && sizeof(q8_block) == 34, "unexpected Q2_0 / Q8_0 block size");

// one 64-element block of prepared activations: planes [0|1] and [2|3] (each 16 elements of 2 Q8_0 halves), the scale of each
// int32 lane after the dot products (dwords 0,1,4,5 come from the first Q8_0 block, 2,3,6,7 from the second), and the offset
// c = sum over the block of y (the weights are v - 1)
struct q2_act { int8_t q[64]; float dyv[8]; float c; };

void q2_prepare(const q8_block * y, int64_t n, q2_act * a) {
    for (int64_t i = 0; i < n/64; ++i) {
        const q8_block & y0 = y[2*i];
        const q8_block & y1 = y[2*i + 1];
        const float d0 = ggml_fp16_to_fp32(y0.d), d1 = ggml_fp16_to_fp32(y1.d);
        int s0 = 0, s1 = 0;
        for (int b = 0; b < 16; ++b) {
            for (int k = 0; k < 4; ++k) {
                const int e = 4*b + k;
                a[i].q[k*16 + b] = e < 32 ? y0.qs[e] : y1.qs[e - 32];
            }
        }
        for (int k = 0; k < 32; ++k) {
            s0 += y0.qs[k];
            s1 += y1.qs[k];
        }
        const float dyv[8] = { d0, d0, d1, d1, d0, d0, d1, d1 };
        memcpy(a[i].dyv, dyv, sizeof(dyv));
        a[i].c = d0*s0 + d1*s1;
    }
}

#ifdef LLAMA_MOE_Q2_X86
// the same body for each target (an always_inline template cannot be compiled for a target its callers add)
#define LLAMA_MOE_Q2_DOT_BODY(DOT)                                                                                         \
    __m256 acc = _mm256_setzero_ps();                                                                                      \
    float corr = 0.0f;                                                                                                     \
    const __m256i sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);                                                         \
    const __m256i sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);                                                         \
    const __m256i m3  = _mm256_set1_epi8(3);                                                                               \
    for (int64_t i = 0; i < n/64; ++i) {                                                                                   \
        const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x[i].qs));                        \
        const __m256i vA = _mm256_and_si256(_mm256_srlv_epi32(q, sh0), m3);                                                \
        const __m256i vB = _mm256_and_si256(_mm256_srlv_epi32(q, sh1), m3);                                                \
        const __m256i yA = _mm256_loadu_si256((const __m256i *) (a[i].q));                                                 \
        const __m256i yB = _mm256_loadu_si256((const __m256i *) (a[i].q + 32));                                            \
        const __m256i s  = DOT;                                                                                            \
        const float dx = _cvtsh_ss(x[i].d);                                                                                \
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(dx), _mm256_loadu_ps(a[i].dyv)), _mm256_cvtepi32_ps(s), acc);  \
        corr += dx*a[i].c;                                                                                                 \
    }                                                                                                                      \
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));                                     \
    r = _mm_hadd_ps(r, r);                                                                                                 \
    r = _mm_hadd_ps(r, r);                                                                                                 \
    return _mm_cvtss_f32(r) - corr;

__attribute__((target("avx2,fma,f16c")))
float q2_dot_avx2(int64_t n, const q2_block * x, const q2_act * a) {
    LLAMA_MOE_Q2_DOT_BODY(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(vA, yA), _mm256_maddubs_epi16(vB, yB)), _mm256_set1_epi16(1)))
}

__attribute__((target("avx2,fma,f16c,avxvnni")))
float q2_dot_avxvnni(int64_t n, const q2_block * x, const q2_act * a) {
    LLAMA_MOE_Q2_DOT_BODY(_mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), vA, yA), vB, yB))
}
#undef LLAMA_MOE_Q2_DOT_BODY

// 4 rows against one activation: the activation loads are shared, each row's arithmetic is q2_dot's (same results)
#define LLAMA_MOE_Q2_DOT4_BODY(DOT)                                                                                        \
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };               \
    float corr[4] = { 0.0f, 0.0f, 0.0f, 0.0f };                                                                            \
    const __m256i sh0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);                                                         \
    const __m256i sh1 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);                                                         \
    const __m256i m3  = _mm256_set1_epi8(3);                                                                               \
    for (int64_t i = 0; i < n/64; ++i) {                                                                                   \
        const __m256i yA  = _mm256_loadu_si256((const __m256i *) (a[i].q));                                                \
        const __m256i yB  = _mm256_loadu_si256((const __m256i *) (a[i].q + 32));                                           \
        const __m256  dyv = _mm256_loadu_ps(a[i].dyv);                                                                     \
        const float   c   = a[i].c;                                                                                        \
        _Pragma("GCC unroll 4")                                                                                            \
        for (int r = 0; r < 4; ++r) {                                                                                      \
            const q2_block & xb = *(const q2_block *) ((const char *) x + r*row_stride + i*sizeof(q2_block));            \
            const __m256i q  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) xb.qs));                     \
            const __m256i vA = _mm256_and_si256(_mm256_srlv_epi32(q, sh0), m3);                                            \
            const __m256i vB = _mm256_and_si256(_mm256_srlv_epi32(q, sh1), m3);                                            \
            const __m256i s  = DOT;                                                                                        \
            const float dx = _cvtsh_ss(xb.d);                                                                              \
            acc[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(dx), dyv), _mm256_cvtepi32_ps(s), acc[r]);               \
            corr[r] += dx*c;                                                                                               \
        }                                                                                                                  \
    }                                                                                                                      \
    for (int r = 0; r < 4; ++r) {                                                                                          \
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));                           \
        v = _mm_hadd_ps(v, v);                                                                                             \
        v = _mm_hadd_ps(v, v);                                                                                             \
        out[r] = _mm_cvtss_f32(v) - corr[r];                                                                               \
    }

__attribute__((target("avx2,fma,f16c")))
void q2_dot4_avx2(int64_t n, const q2_block * x, size_t row_stride, const q2_act * a, float * out) {
    LLAMA_MOE_Q2_DOT4_BODY(_mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(vA, yA), _mm256_maddubs_epi16(vB, yB)), _mm256_set1_epi16(1)))
}

__attribute__((target("avx2,fma,f16c,avxvnni")))
void q2_dot4_avxvnni(int64_t n, const q2_block * x, size_t row_stride, const q2_act * a, float * out) {
    LLAMA_MOE_Q2_DOT4_BODY(_mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), vA, yA), vB, yB))
}
#undef LLAMA_MOE_Q2_DOT4_BODY
#endif

using q2_dot_t = float (*)(int64_t, const q2_block *, const q2_act *);
// rows x, x + row_stride, x + 2*row_stride, x + 3*row_stride (bytes) against one activation, results in out[4]
using q2_dot4_t = void (*)(int64_t, const q2_block *, size_t, const q2_act *, float *);

q2_dot4_t q2_dot4_select() {
    if (const char * e = getenv("LLAMA_MOE_CPU_Q2"); e && atoi(e) == 0) {
        return nullptr;
    }
    if (const char * e = getenv("LLAMA_MOE_CPU_DOT4"); e && atoi(e) == 0) {
        return nullptr;
    }
#ifdef LLAMA_MOE_Q2_X86
    LLAMA_MOE_CPU_INIT();
    if (LLAMA_MOE_CPU_HAS("avx2") && LLAMA_MOE_CPU_HAS("fma") && LLAMA_MOE_CPU_HAS("f16c")) {
        if (LLAMA_MOE_CPU_HAS("avxvnni")) {
            return q2_dot4_avxvnni;
        }
        return q2_dot4_avx2;
    }
#endif
    return nullptr;
}
const char * q2_dot_name();

// the fast Q2_0 dot product this CPU supports, nullptr if none (LLAMA_MOE_CPU_Q2=0 turns it off)
q2_dot_t q2_dot_select() {
    if (const char * e = getenv("LLAMA_MOE_CPU_Q2"); e && atoi(e) == 0) {
        return nullptr;
    }
#ifdef LLAMA_MOE_Q2_X86
    LLAMA_MOE_CPU_INIT();
    if (LLAMA_MOE_CPU_HAS("avx2") && LLAMA_MOE_CPU_HAS("fma") && LLAMA_MOE_CPU_HAS("f16c")) {
        if (LLAMA_MOE_CPU_HAS("avxvnni")) {
            return q2_dot_avxvnni;
        }
        return q2_dot_avx2;
    }
#endif
    return nullptr;
}

// the multi-token i-quant kernel of a weight type (llama-moe-iq.h), nullptr if none, and the fewest tokens of an expert it
// takes (2: one token goes to ggml's vec_dot). Chosen once per type by timing on this CPU, single thread, 256 rows of 4096
// (in cache: the decode is compute-bound): the vpgather or the shuffle decode, whichever is faster at 2 tokens, and 1 token
// too when it beats ggml by 5% (cfl1 i7-8700, IQ3_S at 1 token: gather 112 us vs ggml 186 per 1536x4096 expert, 6 threads;
// Zen 3: gather 0.7x). LLAMA_MOE_CPU_IQ_GATHER=0/1 fixes the decode, LLAMA_MOE_CPU_IQ_MIN=1/2 the token floor
struct iq_pick { llama_moe_iq::dot_mt_t f = nullptr; int min_nt = 2; };

static iq_pick iq_calibrate(ggml_type t) {
    iq_pick r;
    // K-quants (llama-moe-kq.h): the two variants are AVX2 and AVX-VNNI instead of the shuffle and the gather decode
    const bool kq = llama_moe_kq::select(t) != nullptr;
    llama_moe_iq::dot_mt_t f[2] = { kq ? llama_moe_kq::select(t, 0) : llama_moe_iq::select(t, 0),
                                    kq ? llama_moe_kq::select(t, 1) : llama_moe_iq::select(t, 1) };
    if (!f[0] || !f[1]) {
        return r;
    }
    const auto * tr = ggml_get_type_traits_cpu(t);
    const auto * ty = ggml_get_type_traits_cpu(tr->vec_dot_type);
    if (!tr->vec_dot || !ty->from_float) {
        r.f = f[0];
        return r;
    }
    const int64_t n = 4096, rows = 256;
    const size_t rs = ggml_row_size(t, n), bs = ggml_type_size(t);
    std::vector<uint8_t> w(rs*rows);
    uint32_t h = 12345;
    for (auto & b : w) { h = h*1664525u + 1013904223u; b = (uint8_t) (h >> 24); }
    const ggml_fp16_t one = ggml_fp32_to_fp16(0.01f);
    // the fp16 scales of a block: d first (i-quants), d and dmin first (Q4_K, Q5_K), d last (Q6_K)
    for (size_t o = 0; o < w.size(); o += bs) {
        memcpy(&w[t == GGML_TYPE_Q6_K ? o + bs - sizeof(one) : o], &one, sizeof(one));
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) {
            memcpy(&w[o + sizeof(one)], &one, sizeof(one));
        }
    }
    std::vector<float> xf(n);
    for (auto & v : xf) { h = h*1664525u + 1013904223u; v = (float) (h >> 8)/(1 << 24) - 0.5f; }
    std::vector<uint8_t> y(ggml_row_size(tr->vec_dot_type, n)*2);
    ty->from_float(xf.data(), y.data(), n);
    ty->from_float(xf.data(), y.data() + y.size()/2, n);
    const void * ys[2] = { y.data(), y.data() + y.size()/2 };
    float out[2];
    static volatile float sink;
    auto best = [&](auto && fn) {
        double b = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            const int64_t t0 = ggml_time_us();
            for (int64_t i = 0; i < rows; ++i) { fn(w.data() + i*rs); sink = out[0]; }
            b = std::min(b, (double) (ggml_time_us() - t0));
        }
        return b;
    };
    const double tg1 = best([&](const void * row) { tr->vec_dot((int) n, out, 0, row, 0, ys[0], 0, 1); });
    double t1[2], t2[2];
    for (int g = 0; g < 2; ++g) {
        t1[g] = best([&](const void * row) { f[g](n, row, ys, 1, out); });
        t2[g] = best([&](const void * row) { f[g](n, row, ys, 2, out); });
    }
    int g = t2[1] < t2[0] ? 1 : 0;
    if (const char * e = getenv("LLAMA_MOE_CPU_IQ_GATHER"); e && !kq) {
        g = atoi(e) != 0;
    }
    r.f = f[g];
    r.min_nt = t1[g] < 0.95*tg1 ? 1 : 2;
    if (const char * e = getenv("LLAMA_MOE_CPU_IQ_MIN")) {
        r.min_nt = std::clamp(atoi(e), 1, 2);
    }
    LLAMA_LOG_INFO("llama_moe_cache: CPU %s kernel: %s, from %d token%s (per 256 rows: ggml %.0f us, %s %.0f/%.0f, %s %.0f/%.0f at 1/2 tokens)\n",
        ggml_type_name(t), kq ? (g ? "AVX-VNNI" : "AVX2") : g ? "gather decode" : "shuffle decode", r.min_nt, r.min_nt > 1 ? "s" : "", tg1, kq ? "AVX2" : "shuffle", t1[0], t2[0], kq ? "AVX-VNNI" : "gather", t1[1], t2[1]);
    return r;
}

static iq_pick iq_choose(ggml_type t) {
    static std::mutex mu;
    static std::vector<int8_t> done(GGML_TYPE_COUNT, 0);
    static std::vector<iq_pick> tab(GGML_TYPE_COUNT);
    if (t < 0 || t >= GGML_TYPE_COUNT) {
        return iq_pick();
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[t]) {
        tab[t] = llama_moe_iq::select(t) || llama_moe_kq::select(t) ? iq_calibrate(t) : iq_pick();
        done[t] = 1;
    }
    return tab[t];
}

llama_moe_iq::dot_mt_t iq_mt(ggml_type t) {
    return iq_choose(t).f;
}

const char * q2_dot_name() {
#ifdef LLAMA_MOE_Q2_X86
    const q2_dot_t f = q2_dot_select();
    return f == q2_dot_avxvnni ? " (Q2_0 fast path: AVX-VNNI)" : f == q2_dot_avx2 ? " (Q2_0 fast path: AVX2)" : "";
#else
    return "";
#endif
}
} // namespace

namespace {

// LRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
// lookahead prefetch: the router dot products on the host (float weights and input)
typedef float (*la_dot_t)(const float *, const float *, int64_t);
static float la_dot_ref(const float * a, const float * b, int64_t n) {
    float r = 0.0f;
    for (int64_t i = 0; i < n; ++i) r += a[i]*b[i];
    return r;
}
#ifdef LLAMA_MOE_Q2_X86
__attribute__((target("avx2,fma")))
static float la_dot_avx2(const float * a, const float * b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    float r = _mm_cvtss_f32(h);
    for (; i < n; ++i) r += a[i]*b[i];
    return r;
}
#endif
static la_dot_t la_dot_select() {
#ifdef LLAMA_MOE_Q2_X86
    if (LLAMA_MOE_CPU_HAS("avx2") && LLAMA_MOE_CPU_HAS("fma")) {
        return la_dot_avx2;
    }
#endif
    return la_dot_ref;
}

struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // doubly linked list of the slots, head is the least recently used
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1;
    int32_t tail = -1;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;
    std::vector<uint64_t> * hot = nullptr; // LLAMA_MOE_HOT_SAVE: [il*n_expert + e] the calls that selected each expert

    void count_hot(int32_t il) {
        if (hot) {
            for (int32_t e : uniq) {
                (*hot)[(size_t) il*n_expert + e]++;
            }
        }
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head = 0;
        tail = n_slots - 1;
        seen.assign(n_expert, 0);
        if (const char * fq = getenv("LLAMA_MOE_VRAM_FREQ")) {
            const double d = atof(fq);
            if (d > 0.0 && d < 1.0) {
                freq_ld = -std::log(d);
                freq_dt = 1.0/std::max(1, n_layer);
                fscore.assign((size_t) n_layer*n_expert, -INFINITY);
                // LLAMA_MOE_VRAM_FREQ_TRANSIENT=N: a rejected admission is still uploaded, into one of N pool slots (the
                // lowest slot indices, outside the LRU list and the heap) for this call only, instead of going to the CPU
                if (const char * tn = getenv("LLAMA_MOE_VRAM_FREQ_TRANSIENT")) {
                    t_n = std::max(0, std::min(atoi(tn), n_slots/4));
                }
            }
        }
        // LLAMA_MOE_VRAM_RULE=fetch (hybrid decode, the default since 2026-12-12; =lru the old rule): Strata's fetch/admit rule with per-layer slot caps. Usage += tokens
        // routed, *= d every `every` windows of the layer; the floor(share x misses) most-used misses are uploaded; one is
        // cached if usage >= min and >= the usage of the least-used resident of its layer not routed in this window + margin
        // (or a free slot while the layer is under its cap); the others use transient slots (LLAMA_MOE_FR_TRANSIENT, default
        // 0: every slot caches) for this call or go to the CPU. Pair hit rate equals Strata's rule (bench/cache_sim.py). LLAMA_MOE_FR="d,every,min,margin" (default 0.7,4,1,0; cache_sim.py)
        if (const char * r = getenv("LLAMA_MOE_VRAM_RULE"); (r == nullptr || strcmp(r, "lru") != 0) && freq_ld == 0.0) {
            fr_on = true;
            if (const char * f = getenv("LLAMA_MOE_FR")) {
                sscanf(f, "%f,%d,%f,%f", &fr_d, &fr_every, &fr_min, &fr_mg);
                fr_user = true;
            }
            fr_every = std::max(1, fr_every);
            fr_use.assign((size_t) n_layer*n_expert, 0.0f);
            fr_nwin.assign(n_layer, 0);
            t_n = std::max(0, std::min(getenv("LLAMA_MOE_FR_TRANSIENT") ? atoi(getenv("LLAMA_MOE_FR_TRANSIENT")) : 0, n_slots/4));
        }
    }

    size_t n_pair_routed = 0, n_pair_hit = 0;
    bool  fr_on = false;
    bool  fr_floor = getenv("LLAMA_MOE_FR_ROUND") && strcmp(getenv("LLAMA_MOE_FR_ROUND"), "floor") == 0;
    uint64_t fr_rng = 0x9E3779B97F4A7C15ull;
    float fr_d = 0.7f, fr_min = 1.0f, fr_mg = 0.0f;
    bool  fr_user = false;   // LLAMA_MOE_FR set: no automatic margin
    int   fr_every = 4;
    int32_t fr_cap = -1;               // slots per layer (the smallest), set at the first plan
    int32_t n_live = -1;               // KV on demand: the slots still mapped (vram_give), -1: all n_slots
    std::vector<int32_t> fr_capl;      // [il] the layer's slots: (n_slots - t_n) split over the pool's layers, all used
    std::vector<float>   fr_use;       // [il*n_expert + e]
    std::vector<int32_t> fr_nwin;      // [il]
    std::vector<int32_t> fr_res;       // scratch: the layer's residents
    size_t n_fr_admit = 0, n_fr_reject = 0, n_fr_free = 0;

    // prompt batches evict over all layers (plan), so a prompt can leave a layer far below its slots and others above. With a full cache a
    // layer with less than fr_grow % of its cap takes the least recently used slot of a layer above its own cap; before, it kept what it had: with
    // no resident left, every miss went to the CPU for good (issue #13, reported by cristiancabeza262-code). Not up to the whole cap: layers that
    // hold more than their share mostly use it (100 on a 7900 XTX: 70% more copies, no gain). LLAMA_MOE_FR_GROW=0: off
    size_t n_fr_grow = 0;
    const int32_t fr_grow = getenv("LLAMA_MOE_FR_GROW") ? atoi(getenv("LLAMA_MOE_FR_GROW")) : 25;
    std::vector<int32_t> fr_nres;      // scratch: residents per layer
    int32_t fr_over_cap() {
        fr_nres.assign(slot_map.size(), 0);
        for (int32_t s = t_n; s < n_slots; ++s) {
            if (key_of[s] >= 0) {
                fr_nres[key_of[s] / n_expert]++;
            }
        }
        for (int32_t s = head; s >= 0; s = next[s]) {
            const int32_t k = key_of[s];
            if (k >= 0 && fr_nres[k / n_expert] > fr_capl[k / n_expert] && !(n_resv > 0 && resv[s])) {
                return s;
            }
        }
        return -1;
    }

    // transient pool (LLAMA_MOE_VRAM_FREQ_TRANSIENT): the slots, the (layer, expert) pairs mapped to them by the last call
    int32_t t_n = 0;
    bool t_init = false;
    std::vector<std::pair<int32_t, int32_t>> tlive;
    size_t n_transient = 0;
    void t_clear() {
        for (const auto & le : tlive) {
            int32_t * sm = slot_map[le.first];
            if (sm != nullptr && sm[le.second] >= 0 && sm[le.second] < t_n) {
                sm[le.second] = -1;
            }
        }
        tlive.clear();
    }

    // LLAMA_MOE_VRAM_FREQ=<decay per decode step, e.g. 0.99> (hybrid decode, opt-in): the cache keeps the experts of the highest
    // decayed selection count instead of the most recent ones (bench/tier_sim.py: the same hit rate as LRU with 2-4x fewer
    // uploads). Each decode call counts its experts; a miss that the share admits gets a slot only if it now scores above the
    // coldest resident (which it evicts), otherwise the CPU computes it. Scores are logs normalized to time 0
    // (ln s(t) = fscore - t*ln(1/decay)), so their order never changes and a lazy min-heap of the residents works
    double freq_ld = 0.0, freq_t = 0.0, freq_dt = 0.0;
    std::vector<double> fscore;                         // [il*n_expert + e]
    std::vector<std::pair<double, int32_t>> fheap;      // (score, slot) of the residents, lazy min-heap
    std::vector<std::pair<double, int32_t>> fskip;
    size_t n_freq_rejected = 0;

    double freq_bump(int32_t key) {
        const double x = freq_t*freq_ld;
        double & o = fscore[key];
        o = std::isinf(o) ? x : std::max(o, x) + std::log1p(std::exp(-std::fabs(o - x)));
        return o;
    }
    void freq_rebuild() {
        fheap.clear();
        for (int32_t s = 0; s < n_slots; ++s) {
            if (key_of[s] >= 0) {
                fheap.push_back({ fscore[key_of[s]], s });
            }
        }
        std::make_heap(fheap.begin(), fheap.end(), std::greater<>());
    }
    // the slot for a miss of layer il scoring sc: an empty one, or the coldest resident not used by this call if it scores
    // below sc; -1: keep the cache (the CPU computes the miss)
    int32_t freq_victim(int32_t il, double sc) {
        if (key_of[head] < 0) {
            return head;
        }
        if (fheap.empty() || fheap.size() > 4*(size_t) n_slots) {
            freq_rebuild();
        }
        fskip.clear();
        int32_t res = -1;
        while (!fheap.empty()) {
            const auto top = fheap.front();
            const int32_t k = key_of[top.second];
            std::pop_heap(fheap.begin(), fheap.end(), std::greater<>());
            fheap.pop_back();
            if (top.second < t_n) {
                continue; // a transient pool slot (an entry from before the pool was taken)
            }
            if (n_live >= 0 && top.second >= n_live) {
                continue; // given to the KV cache since (KV on demand): unmapped, not an empty slot
            }
            if (n_resv > 0 && resv[top.second]) {
                fskip.push_back(top); // a refill's copy is on its way into it
                continue;
            }
            if (k < 0) {
                res = top.second;
                break;
            }
            if (fscore[k] != top.first) {
                continue; // stale
            }
            if (k / n_expert == il && seen[k % n_expert] == seen_gen) {
                fskip.push_back(top); // used by this call
                continue;
            }
            if (top.first < sc) {
                res = top.second;
            } else {
                fskip.push_back(top);
            }
            break;
        }
        for (const auto & t : fskip) {
            fheap.push_back(t);
            std::push_heap(fheap.begin(), fheap.end(), std::greater<>());
        }
        return res;
    }

    // move slot s to the tail (most recently used)
    void touch(int32_t s) {
        if (s < t_n) {
            return; // a transient pool slot is never in the LRU list
        }
        if (s == tail) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        prev[next[s]] = prev[s];

        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    // take slot s out of the list (lent: never a victim) / put it back first in line (free)
    void unlink(int32_t s) {
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail = prev[s];
        }
        prev[s] = next[s] = -1;
    }
    // slots a refill is copying an expert into (llama_moe_cache::refill_step): key_of is set, slot_map not until the copy is done. Not a victim: the
    // copy would land on the new expert, and if the reserved one came back into another slot meanwhile, evicting its key here would unmap it (slot -1 in
    // a batch: illegal memory access, Qwen3.8 IQ3_S, 30-token follow-ups after a 16k prompt, 2026-12-29)
    std::vector<uint8_t> resv;
    int32_t n_resv = 0;
    void reserve(int32_t s, bool on) {
        if (resv.empty()) {
            resv.assign(n_slots, 0);
        }
        n_resv += (int32_t) on - (int32_t) resv[s];
        resv[s] = on;
    }
    // the least recently used slot that may be evicted, -1: none
    int32_t victim() const {
        int32_t s = head;
        while (n_resv > 0 && s >= 0 && resv[s]) {
            s = next[s];
        }
        return s;
    }
    void push_head(int32_t s) {
        prev[s] = -1;
        next[s] = head;
        if (head >= 0) {
            prev[head] = s;
        } else {
            tail = s;
        }
        head = s;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
        int32_t victim = -1; // the key (il*n_expert + e) the slot held before, -1: none
        bool transient = false; // LLAMA_MOE_VRAM_FREQ_TRANSIENT: a pool slot for this call only (not cached)
    };

    // give a slot to each expert selected by ids in layer il, the misses evict the least recently used experts
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        if (t_n > 0) {
            t_clear(); // a prompt batch after a decode call: the last call's transient mappings are not cached experts
        }
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        count_hot(il);
        if (uniq.size() + n_resv > (size_t) (n_live >= 0 ? n_live : n_slots)) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // hits go to the tail first, so the head can be evicted below
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = victim();
            const int32_t vk = key_of[s];
            if (vk >= 0) {
                slot_map[vk / n_expert][vk % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            fills.push_back({ e, s, vk });
        }
        return true;
    }

    // hybrid mode: like plan, but only n_admit of the misses get a slot (those selected by the most tokens first),
    // the others are returned in rest and stay uncached. tail_rank > 0 (LLAMA_MOE_TAIL_SKIP, approximate): a missed expert
    // that every token routes at rank >= tail_rank (ids are in router order, n_used per token) goes to skipped instead:
    // neither uploaded nor computed, its contribution is zero (the other weights are not renormalized)
    void plan_hybrid(int32_t il, const int32_t * ids, size_t n_ids, double share, std::vector<fill> & fills, std::vector<int32_t> & rest, size_t & n_hit,
            int32_t n_used = 0, int32_t tail_rank = 0, std::vector<int32_t> * skipped = nullptr) {
        fills.clear();
        rest.clear();
        if (t_n > 0) {
            if (!t_init) {
                // the pool: slots 0..t_n-1 (prompt-time lending takes the top of the group), emptied and unlinked
                for (int32_t s = 0; s < t_n; ++s) {
                    const int32_t k = key_of[s];
                    if (k >= 0) {
                        slot_map[k / n_expert][k % n_expert] = -1;
                        key_of[s] = -1;
                    }
                    unlink(s);
                }
                t_init = true;
            }
            t_clear();
        }
        if (skipped) {
            skipped->clear();
        }
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        count.resize(n_expert);
        if (tail_rank > 0) {
            min_rank.resize(n_expert);
        }
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                count[ids[i]] = 0;
                if (tail_rank > 0) {
                    min_rank[ids[i]] = INT32_MAX;
                }
                uniq.push_back(ids[i]);
            }
            count[ids[i]]++;
            if (tail_rank > 0) {
                min_rank[ids[i]] = std::min(min_rank[ids[i]], (int32_t) (i % n_used));
            }
        }

        count_hot(il);
        int32_t * slots = slot_map[il];
        // (token, expert) pairs of decode-size calls and those found in VRAM (Strata's metric: hits / all routed pairs)
        const bool pdec = n_used > 0 && n_ids <= (size_t) 8*n_used;
        if (pdec) n_pair_routed += n_ids;
        const bool freq = freq_ld > 0.0 && share > 0.0;
        if (freq) {
            freq_t += freq_dt;
            for (int32_t e : uniq) {
                const double sc = freq_bump(il*n_expert + e);
                if (slots[e] >= 0) {
                    fheap.push_back({ sc, slots[e] });
                    std::push_heap(fheap.begin(), fheap.end(), std::greater<>());
                }
            }
        }

        std::vector<int32_t> & misses = rest;
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
                if (pdec) n_pair_hit += count[e];
            } else if (tail_rank > 0 && skipped && min_rank[e] >= tail_rank) {
                skipped->push_back(e);
            } else {
                misses.push_back(e);
            }
        }
        if (fr_on && share > 0.0 && n_used > 0 && n_ids <= (size_t) 8*n_used) {
            if (fr_cap < 0) {
                int32_t nl = 0;
                for (int32_t * m : slot_map) nl += m != nullptr;
                const int32_t avail = (n_live >= 0 ? n_live : n_slots) - t_n, base = std::max(1, avail / std::max(1, nl)), rem = avail - base*nl;
                fr_cap = base;
                fr_capl.assign(slot_map.size(), base);
                int32_t j = 0;
                for (size_t l = 0; l < slot_map.size(); ++l) {
                    if (slot_map[l] != nullptr) fr_capl[l] = base + (j++ < rem ? 1 : 0);
                }
            }
            float * use = fr_use.data() + (size_t) il*n_expert;
            for (int32_t e : uniq) use[e] += (float) count[e];
            // share x misses copies per window, rounded at random (floor + 1 with the fraction's probability) so the share holds
            // on average when share x misses < 1: with floor, DS4.1 (6 experts per token, share 0.15, 4-6 misses) copied
            // nothing after the free slots filled (cache_sim pair hit 31% vs 80%; Qwen4 8 GB and Qwen3.8 24 GB +0.4 points, CPU
            // experts -8% / -23%). LLAMA_MOE_FR_ROUND=floor: the old rule
            const double xf = share*misses.size();
            size_t n_fetch = (size_t) std::floor(xf);
            if (!fr_floor) {
                fr_rng ^= fr_rng << 13; fr_rng ^= fr_rng >> 7; fr_rng ^= fr_rng << 17;   // xorshift64, fixed seed: reproducible runs
                n_fetch += (double) (fr_rng >> 11) * (1.0/9007199254740992.0) < xf - std::floor(xf);
            }
            n_fetch = std::min(misses.size(), n_fetch);
            std::stable_sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
            fr_res.clear();
            for (int32_t e = 0; e < n_expert; ++e) {
                if (slots[e] >= t_n) fr_res.push_back(e);   // cached (not a transient slot of this call)
            }
            fkeep.clear();
            for (size_t i = 0; i < misses.size(); ++i) {
                const int32_t e = misses[i];
                int32_t s = -1;
                if (i < n_fetch && use[e] >= fr_min) {
                    if ((int32_t) fr_res.size() < fr_capl[il] && head >= 0 && key_of[head] < 0) {
                        s = head;
                        n_fr_free++;
                    } else if (const int32_t o = (int64_t) fr_res.size()*100 < (int64_t) fr_capl[il]*fr_grow ? fr_over_cap() : -1; o >= 0) {
                        s = o;
                        n_fr_grow++;
                    } else {
                        int32_t v = -1;
                        for (int32_t r : fr_res) {
                            if (seen[r] == seen_gen) continue;   // routed in this window
                            if (v < 0 || use[r] < use[v]) v = r;
                        }
                        if (v >= 0 && use[e] >= use[v] + fr_mg) {
                            s = slots[v];
                            fr_res.erase(std::find(fr_res.begin(), fr_res.end(), v));
                        }
                    }
                }
                if (s >= 0) {
                    const int32_t vk = key_of[s];
                    if (vk >= 0) {
                        slot_map[vk / n_expert][vk % n_expert] = -1;
                    }
                    key_of[s] = il*n_expert + e;
                    slots[e] = s;
                    touch(s);
                    fills.push_back({ e, s, vk });
                    fr_res.push_back(e);
                    n_fr_admit++;
                    continue;
                }
                if (i < n_fetch && t_n > 0 && (int32_t) tlive.size() < t_n) {
                    const int32_t ts = (int32_t) tlive.size();
                    slots[e] = ts;
                    tlive.push_back({ il, e });
                    fills.push_back({ e, ts, -1, true });
                    n_transient++;
                    n_fr_reject++;
                    continue;
                }
                n_fr_reject += i < n_fetch;
                fkeep.push_back(e);
            }
            misses.swap(fkeep);
            if (++fr_nwin[il] % fr_every == 0) {
                for (int32_t e = 0; e < n_expert; ++e) use[e] *= fr_d;
            }
            return;
        }
        const size_t n_admit = std::min(misses.size(), (size_t) std::lround(share*misses.size()));
        std::stable_sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) { return count[a] > count[b]; });
        if (freq) {
            // the admitted misses that beat the coldest resident get its slot, the others stay with the CPU
            fkeep.clear();
            for (size_t i = 0; i < misses.size(); ++i) {
                const int32_t e = misses[i];
                const int32_t key = il*n_expert + e;
                const int32_t s = i < n_admit ? freq_victim(il, fscore[key]) : -1;
                if (s < 0) {
                    n_freq_rejected += i < n_admit;
                    if (i < n_admit && t_n > 0 && (int32_t) tlive.size() < t_n) {
                        const int32_t ts = (int32_t) tlive.size();
                        slots[e] = ts;
                        tlive.push_back({ il, e });
                        fills.push_back({ e, ts, -1, true });
                        n_transient++;
                        continue;
                    }
                    fkeep.push_back(e);
                    continue;
                }
                const int32_t vk = key_of[s];
                if (vk >= 0) {
                    slot_map[vk / n_expert][vk % n_expert] = -1;
                }
                key_of[s] = key;
                slots[e] = s;
                touch(s);
                fills.push_back({ e, s, vk });
                fheap.push_back({ fscore[key], s });
                std::push_heap(fheap.begin(), fheap.end(), std::greater<>());
            }
            misses.swap(fkeep);
            return;
        }
        std::sort(misses.begin(), misses.begin() + n_admit);
        size_t n_done = 0;
        for (; n_done < n_admit; ++n_done) {
            const int32_t e = misses[n_done];
            const int32_t s = victim();
            const int32_t vk = s >= 0 ? key_of[s] : -1;
            if (s < 0 || (vk >= 0 && vk / n_expert == il && seen[vk % n_expert] == seen_gen)) {
                break; // every slot holds an expert of this batch (a small group: few layers with this expert type): the CPU computes the rest.
                       // Taking the slot would leave that expert without one (slot -1 in the batch)
            }
            if (vk >= 0) {
                slot_map[vk / n_expert][vk % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            fills.push_back({ e, s, vk });
        }
        misses.erase(misses.begin(), misses.begin() + n_done);
    }

    std::vector<int32_t> fkeep;
    std::vector<int32_t> count; // [n_expert] tokens that select each expert, valid for the experts in uniq
    std::vector<int32_t> min_rank; // [n_expert] best router rank of each expert in uniq (tail skip)
};

// LLAMA_MOE_ARENA_MIB=N (hybrid decode, experts mapped from the model file, Linux): N MiB of host memory (pinned when the
// device has a host buffer type) holding whole experts, all their tensors. A layer's missed experts (the uploads and the
// CPU's) that are not in it are read from the file with O_DIRECT, all at once, in chunks, by a pool of reader threads and
// the caller; the uploads and the CPU job then read them from the arena. On a box whose RAM is far below the model, the
// page faults of a mapped file read one page range at a time (the drive at queue depth ~1); these reads keep it at depth
// 4+. Only decode plans fill it (a prefill never evicts). LRU; the slots used in this and the previous call are not evicted
// (the previous layer's CPU job may still read them). Lossless: an expert that does not fit or fails to read comes from
// the mapping as before.
// LLAMA_MOE_FAULT_THREADS=N (same conditions, no arena): the same pool only touches the missed experts' pages of the mapping,
// in parallel, before the uploads and the CPU job read them: the page cache keeps its capacity, the drive gets depth N+1
struct moe_arena {
    struct part { int fd = -1; uint64_t off = 0; size_t nb2 = 0; const uint8_t * map = nullptr; }; // per (layer, tensor): file, offset of expert 0, bytes, mapping
    struct chunk { int fd; uint64_t off; size_t n; uint8_t * dst; int32_t slot; const uint8_t * src; int32_t pi = -1; };
    bool touch_only = false;
    bool no_wait    = false;  // LLAMA_MOE_FAULT_NOWAIT=1: post the touches and return, the readers of the data fault on the rest
    bool bulk       = false;  // the posted jobs are a shadow pass's read-ahead (touch_bulk)
    const int how   = getenv("LLAMA_MOE_FAULT_HOW") ? atoi(getenv("LLAMA_MOE_FAULT_HOW")) : 2; // see work()
    std::unordered_map<int, int> fd_buf;     // O_DIRECT fd -> a buffered fd of the same file (LLAMA_MOE_FAULT_HOW=3)
    size_t n_bulk = 0, n_bulk_skip = 0;
    volatile uint64_t sink = 0;
    // LLAMA_MOE_FAULT_TIMING=1: each touch batch from posting to its last piece, with the drive's sectors read meanwhile
    // (/sys/dev/block/<dev>/stat of the model's partition): the read rate inside the bursts, which the 1 s means hide
    const bool timing = getenv("LLAMA_MOE_FAULT_TIMING") && atoi(getenv("LLAMA_MOE_FAULT_TIMING")) != 0;
    int stat_fd = -1;
    bool stat_tried = false;
    int64_t tb_t0 = 0;
    uint64_t tb_sec0 = 0;
    size_t tb_n = 0, tb_n_read = 0;
    double tb_us = 0.0, tb_us_read = 0.0, tb_bytes = 0.0, tb_bytes_by_rate[4] = {};   // rate < 1, 1-2, 2-3, >= 3 GB/s
    uint64_t sectors_read() const {
#ifndef __linux__
        return 0;
#else
        char buf[256];
        const ssize_t r = stat_fd >= 0 ? pread(stat_fd, buf, sizeof(buf) - 1, 0) : -1;
        if (r <= 0) {
            return 0;
        }
        buf[r] = 0;
        unsigned long long v[3] = {};
        sscanf(buf, "%llu %llu %llu", &v[0], &v[1], &v[2]);
        return v[2];
#endif
    }
    std::atomic<size_t> fin{0};
    void batch_begin() {
        fin.store(0, std::memory_order_relaxed);
        if (!timing) {
            return;
        }
#ifdef __linux__
        if (stat_fd < 0 && !stat_tried) {
            // the device of the first expert's mapping, from /proc/self/maps (touch mode holds no file descriptors)
            stat_tried = true;
            const uintptr_t x = [&] { for (const auto & pl : parts) { if (!pl.empty()) return (uintptr_t) pl[0].map; } return (uintptr_t) 0; }();
            std::ifstream f("/proc/self/maps");
            for (std::string line; x != 0 && std::getline(f, line); ) {
                unsigned long a, b, off;
                unsigned int ma, mi;
                char perms[8];
                if (sscanf(line.c_str(), "%lx-%lx %7s %lx %x:%x", &a, &b, perms, &off, &ma, &mi) == 6 && x >= a && x < b) {
                    char path[96];
                    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/stat", ma, mi);
                    stat_fd = open(path, O_RDONLY);
                    LLAMA_LOG_INFO("llama_moe_cache: fault batch timing: %s (fd %d), %llu sectors read so far\n", path, stat_fd, (unsigned long long) sectors_read());
                    break;
                }
            }
        }
#endif
        tb_t0   = ggml_time_us();
        tb_sec0 = sectors_read();
    }
    // by the reader that finishes the batch's last piece
    void batch_end() {
        const double dt = (double) (ggml_time_us() - tb_t0);
        const double b  = 512.0*(double) (sectors_read() - tb_sec0);
        tb_n++;
        tb_us += dt;
        if (b > 0) {
            tb_n_read++;
            tb_us_read += dt;
            tb_bytes   += b;
            const double gbs = b/std::max(dt, 1.0)/1e3;
            tb_bytes_by_rate[gbs < 1 ? 0 : gbs < 2 ? 1 : gbs < 3 ? 2 : 3] += b;
        }
    }

    static constexpr size_t align = 4096;
    int32_t n_expert = 0, n_parts = 0, n_slots = 0;
    size_t  slot_size = 0, chunk_size = 1 << 20;  // slot_size: the largest pool's
    // pools: the layers whose experts need the same slot size share one, with its own LRU list and a share of the memory
    // in proportion to its experts' bytes (mixed-quant models: DS4.1 8.7-11.5 MiB per expert, one size would waste ~20%)
    std::vector<int32_t> pool_of;                 // [il] -1: not in the arena
    std::vector<size_t>  pool_size;               // [pool] slot size
    std::vector<double>  pool_weight;             // [pool] bytes of all its experts
    std::vector<int32_t> phead, ptail;            // [pool] its LRU list, least recently used at head
    std::vector<int32_t> pool_of_slot;            // [slot]
    std::vector<size_t>  slot_addr;               // [slot] offset from base
    std::vector<std::vector<size_t>> part_off;    // [il][ip] offset of a part's buffer in the layer's slots
    uint8_t * base = nullptr;
    std::vector<std::vector<part>> parts;         // [il][ip], empty: the layer is not in the arena
    std::vector<std::vector<int32_t>> slot_of;    // [il][e], -1: not in the arena
    std::vector<int64_t>  key_of;                 // [slot] il*n_expert + e, -1: free
    std::vector<uint64_t> stamp;                  // [slot] the call that last used it
    std::vector<int32_t>  prv, nxt;               // [slot] its pool's LRU list
    std::vector<const uint8_t *> ptr;             // [slot*n_parts + ip] the expert's data in the slot
    std::vector<uint8_t>  bad;                    // [slot] a read of the current call failed
    uint64_t call = 0;
    std::vector<int> fds;
    std::unordered_map<int, uint64_t> fsize;      // O_DIRECT fd -> file size (a read may end at the end of the file)
    bool cold_now = false;                        // ensure_cold(): a prompt's reads, see there
    // store mode, decode: the reads are posted and ensure returns; the uploads and the CPU job wait for each expert's part
    // (get_ready) instead of the whole layer (LLAMA_MOE_ARENA_ASYNC=0: wait in ensure as before)
    bool async_reads = false;
    std::unique_ptr<std::atomic<int32_t>[]> pend;  // [slot*n_parts + ip] chunks still being read
    std::vector<int32_t> filled_prev;             // the last async call's new slots (failed reads cleared at the next call)
    mutable std::atomic<int64_t> t_ready_us{0};
    mutable std::atomic<size_t>  n_ready_waits{0};
    FILE * trace = getenv("LLAMA_MOE_ARENA_TRACE") ? fopen(getenv("LLAMA_MOE_ARENA_TRACE"), "wb") : nullptr;
    size_t n_cold_calls = 0, n_cold_reads = 0, n_cold_hits = 0;
    static constexpr size_t pad_after = 512;      // valid bytes read past each expert (the prompt copies' MMQ padding)

    // the reader pool: the caller posts the chunks of a call, the readers and the caller take them, the caller waits for all
    std::vector<chunk> jobs;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> exit{false};
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<std::thread> readers;

    size_t n_calls = 0, n_hits = 0, n_reads = 0, n_full = 0, n_fail = 0;
    // LLAMA_MOE_FAULT_PRED: the next layer's predicted experts touched with this layer's, and how many it then missed
    int32_t pred_il = -1;
    std::vector<int32_t> pred_last;
    size_t n_pred = 0, n_pred_used = 0, n_pred_miss = 0, n_pred_calls = 0;
    double bytes = 0.0, t_us = 0.0;

    ~moe_arena() {
        if (trace) {
            fclose(trace);
        }
        exit.store(true);
        {
            std::lock_guard<std::mutex> lock(mtx);
            gen++;
        }
        cv.notify_all();
        for (auto & t : readers) {
            t.join();
        }
#ifdef __linux__
        for (int fd : fds) {
            close(fd);
        }
#endif
    }

    // the file and offset of each mapped expert tensor, from /proc/self/maps; false: some tensor is not file-mapped
    bool init(const std::vector<std::vector<ggml_tensor *>> & experts, int32_t n_exp) {
#ifdef __linux__
        if (touch_only) {
            // no file needed: only the mapping's addresses
            n_expert = n_exp;
            parts.assign(experts.size(), {});
            slot_of.assign(experts.size(), {});
            for (size_t il = 0; il < experts.size(); ++il) {
                for (const ggml_tensor * w : experts[il]) {
                    parts[il].push_back({ -1, 0, w->nb[2], (const uint8_t *) w->data });
                }
                if (!parts[il].empty()) {
                    n_parts = (int32_t) parts[il].size();
                    slot_of[il].assign(n_expert, -1);
                }
            }
            return n_parts > 0;
        }
        struct mapping { uintptr_t a, b; uint64_t off; std::string path; };
        std::vector<mapping> maps;
        std::ifstream f("/proc/self/maps");
        for (std::string line; std::getline(f, line); ) {
            unsigned long a, b, off;
            char perms[8], dev[16];
            unsigned long inode;
            int n = 0;
            if (sscanf(line.c_str(), "%lx-%lx %7s %lx %15s %lu %n", &a, &b, perms, &off, dev, &inode, &n) < 6 || inode == 0 || n <= 0) {
                continue;
            }
            const std::string path = line.substr(n);
            if (!path.empty() && path[0] == '/') {
                maps.push_back({ a, b, off, path });
            }
        }
        std::map<std::string, int> fd_of;
        n_expert = n_exp;
        parts.assign(experts.size(), {});
        slot_of.assign(experts.size(), {});
        std::vector<size_t> max_nb2;
        for (size_t il = 0; il < experts.size(); ++il) {
            if (experts[il].empty()) {
                continue;
            }
            std::vector<part> ps;
            for (const ggml_tensor * w : experts[il]) {
                const uintptr_t p = (uintptr_t) w->data;
                const mapping * m = nullptr;
                for (const mapping & mm : maps) {
                    if (p >= mm.a && p + ggml_nbytes(w) <= mm.b) {
                        m = &mm;
                        break;
                    }
                }
                if (m == nullptr) {
                    LLAMA_LOG_WARN("llama_moe_cache: arena: %s is not mapped from a file, no arena\n", w->name);
                    return false;
                }
                auto it = fd_of.find(m->path);
                if (it == fd_of.end()) {
                    const int fd = open(m->path.c_str(), O_RDONLY | O_DIRECT);
                    if (fd < 0) {
                        LLAMA_LOG_WARN("llama_moe_cache: arena: cannot open %s with O_DIRECT, no arena\n", m->path.c_str());
                        return false;
                    }
                    fds.push_back(fd);
                    it = fd_of.emplace(m->path, fd).first;
                    struct stat st_f;
                    fsize[fd] = fstat(fd, &st_f) == 0 ? (uint64_t) st_f.st_size : UINT64_MAX;
                    if (how == 3) {
                        const int fb = open(m->path.c_str(), O_RDONLY);
                        if (fb >= 0) {
                            fds.push_back(fb);
                            fd_buf[fd] = fb;
                        }
                    }
                }
                ps.push_back({ it->second, m->off + (p - m->a), w->nb[2], (const uint8_t *) w->data });
            }
            if (n_parts == 0) {
                n_parts = (int32_t) ps.size();
                max_nb2.assign(n_parts, 0);
            }
            GGML_ASSERT((int32_t) ps.size() == n_parts);
            for (int32_t ip = 0; ip < n_parts; ++ip) {
                max_nb2[ip] = std::max(max_nb2[ip], ps[ip].nb2);
            }
            parts[il] = std::move(ps);
            slot_of[il].assign(n_expert, -1);
        }
        // a part's buffer holds the aligned range around the expert: up to one block before and one after
        GGML_UNUSED(max_nb2);
        slot_size = 0;
        pool_of.assign(parts.size(), -1);
        part_off.assign(parts.size(), {});
        std::map<size_t, int32_t> pool_by_size;
        for (size_t il = 0; il < parts.size(); ++il) {
            if (parts[il].empty()) {
                continue;
            }
            size_t sz = 0;
            for (const part & p : parts[il]) {
                part_off[il].push_back(sz);
                sz += GGML_PAD(p.nb2, align) + 2*align;
            }
            auto it = pool_by_size.find(sz);
            if (it == pool_by_size.end()) {
                it = pool_by_size.emplace(sz, (int32_t) pool_size.size()).first;
                pool_size.push_back(sz);
                pool_weight.push_back(0.0);
            }
            pool_of[il] = it->second;
            pool_weight[it->second] += (double) n_expert*sz;
            slot_size = std::max(slot_size, sz);
        }
        return n_parts > 0;
#else
        GGML_UNUSED(experts); GGML_UNUSED(n_exp);
        return false;
#endif
    }

    // all the experts' bytes in slots
    size_t all_bytes() const {
        double w = 0.0;
        for (double x : pool_weight) {
            w += x;
        }
        return (size_t) w;
    }

    void start(uint8_t * mem, size_t size, int n_threads) {
        base    = mem;
        const double w_all = std::max(1.0, (double) all_bytes());
        n_slots = 0;
        size_t off = 0;
        phead.assign(pool_size.size(), -1);
        ptail.assign(pool_size.size(), -1);
        // each pool at least LLAMA_MOE_ARENA_POOL_MIN (default 0) layers' worth of slots when the arena holds that: a pool of one
        // or two layers sized by its byte share alone holds fewer slots than one layer has experts, and a prompt pass (layer
        // streaming reads a whole layer, protecting the one before) then leaves part of that layer unplaced, uploaded from the
        // mapping by page faults (pcbox DS4.1 16k layer-major: 4 such layers, +25 s). The rest proportionally, as before
        // default only with LLAMA_LAYER_MAJOR: it costs decode (pcbox 64 GB DS4.1 W1 12.46 / 12.09 vs 13.26 tok/s without, decode
        // arena hit 90.0 vs 92.2%: the big pools lose slots)
        // off by default since the bounce ring (llama_context::stream_bounce) reads what a short pool cannot place at the drive's
        // rate (pcbox 16k layer-major: 3.9 GB in 2.9 s, ttft 75.0 s without the minimum)
        static const int pool_min_layers = getenv("LLAMA_MOE_ARENA_POOL_MIN") ? atoi(getenv("LLAMA_MOE_ARENA_POOL_MIN")) : 0;
        std::vector<double> n_min(pool_size.size(), 0.0);
        double min_bytes = 0.0, rest_w = 0.0;
        for (size_t ip = 0; ip < pool_size.size(); ++ip) {
            n_min[ip] = std::min(pool_weight[ip]/pool_size[ip], (double) pool_min_layers*n_expert);
            min_bytes += n_min[ip]*pool_size[ip];
            rest_w    += pool_weight[ip] - n_min[ip]*pool_size[ip];
        }
        const bool use_min = pool_min_layers > 0 && min_bytes < 0.6*(double) size;
        for (size_t ip = 0; ip < pool_size.size(); ++ip) {
            const double n_all = pool_weight[ip]/pool_size[ip];
            const int32_t n = use_min ?
                (int32_t) std::min(n_all, n_min[ip] + (rest_w > 0.0 ? ((double) size - min_bytes)*(pool_weight[ip] - n_min[ip]*pool_size[ip])/rest_w/pool_size[ip] : 0.0)) :
                (int32_t) std::min<double>(n_all, (double) size*pool_weight[ip]/w_all/pool_size[ip]);
            if (getenv("LLAMA_MOE_ARENA_POOL_LOG")) {
                LLAMA_LOG_INFO("llama_moe_cache: arena pool %zu: %d of %.0f slots of %zu bytes\n", ip, n, n_all, pool_size[ip]);
            }
            for (int32_t j = 0; j < n; ++j) {
                const int32_t s = n_slots++;
                slot_addr.push_back(off);
                pool_of_slot.push_back((int32_t) ip);
                prv.push_back(j > 0 ? s - 1 : -1);
                nxt.push_back(j + 1 < n ? s + 1 : -1);
                off += pool_size[ip];
            }
            if (n > 0) {
                phead[ip] = n_slots - n;
                ptail[ip] = n_slots - 1;
            }
        }
        GGML_ASSERT(off <= size);
        key_of.assign(n_slots, -1);
        stamp.assign(n_slots, 0);
        ptr.assign((size_t) n_slots*n_parts, nullptr);
        bad.assign(n_slots, 0);
        pend.reset(new std::atomic<int32_t>[(size_t) n_slots*n_parts]);
        for (size_t i = 0; i < (size_t) n_slots*n_parts; ++i) {
            pend[i].store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < n_threads; ++i) {
            readers.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lock(mtx);
                        cv.wait(lock, [&] { return gen.load() != seen; });
                        seen = gen.load();
                    }
                    if (exit.load()) {
                        return;
                    }
                    work();
                }
            });
        }
    }

    void work() {
#ifdef __linux__
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < jobs.size(); ) {
            const chunk & c = jobs[i];
            if (c.src != nullptr) {
                // LLAMA_MOE_FAULT_HOW: 2 (default) madvise(MADV_WILLNEED) then touch: the kernel reads the range in large
                // requests (pcbox 32 GB: +13%, 2.5k vs 8k major faults/s); 0 touch one byte per page only (the model mapping is
                // MADV_RANDOM, so each fault reads little), 1 madvise(MADV_POPULATE_READ) (-33%), 3 a buffered pread of the
                // range into a scratch buffer (no gain)
                if (how == 1) {
                    const uintptr_t a = (uintptr_t) c.src & ~(uintptr_t) 4095;
                    madvise((void *) a, (uintptr_t) c.src + c.n - a, 23 /* MADV_POPULATE_READ */);
                } else if (how == 3 && c.fd >= 0) {
                    thread_local std::vector<uint8_t> scratch;
                    scratch.resize(c.n);
                    const auto it = fd_buf.find(c.fd);
                    if (it != fd_buf.end()) {
                        size_t got = 0;
                        while (got < c.n) {
                            const ssize_t r = pread(it->second, scratch.data() + got, c.n - got, (off_t) (c.off + got));
                            if (r <= 0) {
                                break;
                            }
                            got += (size_t) r;
                        }
                    }
                } else {
                    if (how == 2) {
                        const uintptr_t a = (uintptr_t) c.src & ~(uintptr_t) 4095;
                        madvise((void *) a, (uintptr_t) c.src + c.n - a, MADV_WILLNEED);
                    }
                    uint64_t acc = 0;
                    for (size_t o = 0; o < c.n; o += align) {
                        acc += c.src[o];
                    }
                    sink += acc;
                }
                // the batch's end is taken before the last piece counts as done (the caller then reuses the batch fields)
                if (timing && fin.fetch_add(1, std::memory_order_acq_rel) + 1 == jobs.size()) {
                    batch_end();
                }
                done.fetch_add(1, std::memory_order_acq_rel);
                continue;
            }
            size_t got = 0;
            while (got < c.n) {
                const int64_t r = llama_pread_direct(c.fd, c.dst + got, c.n - got, c.off + got);
                if (r <= 0) {
                    break;
                }
                got += (size_t) r;
            }
            // a short read at the end of the file is fine: the rest (padding past the last expert) is zeroed
            if (got < c.n) {
                const auto fz = fsize.find(c.fd);
                if (fz != fsize.end() && c.off + got >= fz->second) {
                    memset(c.dst + got, 0, c.n - got);
                } else {
                    bad[c.slot] = 1;
                }
            }
            if (c.pi >= 0) {
                pend[c.pi].fetch_sub(1, std::memory_order_acq_rel);
            }
            done.fetch_add(1, std::memory_order_acq_rel);
        }
#endif
    }

    // slot j becomes the most recently used
    void touch(int32_t j) {
        int32_t & head = phead[pool_of_slot[j]];
        int32_t & tail = ptail[pool_of_slot[j]];
        if (j == tail) {
            return;
        }
        if (prv[j] >= 0) nxt[prv[j]] = nxt[j]; else head = nxt[j];
        prv[nxt[j]] = prv[j];
        prv[j] = tail;
        nxt[j] = -1;
        nxt[tail] = j;
        tail = j;
    }

    // slot j becomes the least recently used (the first victim once this and the next call are over)
    void to_head(int32_t j) {
        int32_t & head = phead[pool_of_slot[j]];
        int32_t & tail = ptail[pool_of_slot[j]];
        if (j == head) {
            return;
        }
        if (nxt[j] >= 0) prv[nxt[j]] = prv[j]; else tail = prv[j];
        nxt[prv[j]] = nxt[j];
        nxt[j] = head;
        prv[j] = -1;
        prv[head] = j;
        head = j;
    }

    // a prompt's experts: read like a decode call's, but the new ones go to the cold end and the ones already here do not
    // move, so a long prompt passes through the coldest slots instead of pushing the decode's hot set out
    void ensure_cold(int32_t il, const int32_t * es, size_t n, bool fresh = false) {
        if (base == nullptr || touch_only || slot_of[il].empty() || n == 0) {
            return;
        }
        if (fresh) {
            call++;   // the previous call's slots become victims (ensure protects this call's and the one before)
        }
        cold_now = true;
        n_cold_calls++;
        const size_t r0 = n_reads, h0 = n_hits;
        ensure(il, es, n);
        n_cold_reads += n_reads - r0;
        n_cold_hits  += n_hits - h0;
        cold_now = false;
    }

    // experts just uploaded to the VRAM cache: their slots to the cold end (exclusive caching: the GPU holds them now; the
    // stamps keep them for this and the next call, so the copies finish first). LLAMA_MOE_ARENA_DEMOTE=1 (off by default:
    // pcbox 32 GB Qwen 20.7 / 17.4 vs 22.5 / 23.6 without, reads +15%: the VRAM cache turns over, its experts come back)
    size_t n_demoted = 0;
    void demote(int32_t il, const int32_t * es, size_t n) {
        if (base == nullptr || touch_only || slot_of[il].empty()) {
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            const int32_t s = slot_of[il][es[i]];
            if (s >= 0) {
                to_head(s);
                n_demoted++;
            }
        }
    }

    // exclusive mode (LLAMA_MOE_ARENA_EXCL, store mode): each expert is in VRAM or in the arena, not both, so their sum is the
    // RAM's capacity (bench/tier_sim.py: 3x fewer SSD reads than the inclusive arena on the 32 GB trace). release: an expert
    // just uploaded to VRAM leaves the arena (its slot unmapped, to the cold end; the stamp keeps it for this and the next
    // call, so the upload reads it first). claim_wb: a slot for an expert the VRAM cache evicts, which the caller copies back
    // into it from the device on the compute stream (done by the next layer call's sync, before anyone reads it); dst gets
    // each part's start. False when the expert is still here (moved to the hot end) or no slot is free of this call
    size_t n_released = 0, n_wb = 0, n_wb_here = 0, n_wb_full = 0;
    void release(int32_t il, int32_t e) {
        if (base == nullptr || touch_only || slot_of[il].empty()) {
            return;
        }
        int32_t & s = slot_of[il][e];
        if (s < 0) {
            return;
        }
        key_of[s] = -1;
        to_head(s);
        s = -1;
        n_released++;
    }
    // LLAMA_MOE_ARENA_EXCL_VERIFY=1 (test): a copied back expert compared with the model file (through the mapping)
    size_t n_verified = 0, n_verify_bad = 0;
    void verify(int32_t il, int32_t e) {
        const int32_t s = slot_of[il][e];
        if (s < 0) {
            return;
        }
        for (int32_t ip = 0; ip < n_parts; ++ip) {
            const part & p = parts[il][ip];
            if (memcmp(ptr[(size_t) s*n_parts + ip], p.map + (size_t) e*p.nb2, p.nb2) != 0) {
                n_verify_bad++;
                LLAMA_LOG_WARN("llama_moe_cache: arena verify: layer %d expert %d part %d differs from the file\n", il, e, ip);
            }
        }
        n_verified++;
    }
    bool claim_wb(int32_t il, int32_t e, uint8_t ** dst) {
        if (base == nullptr || touch_only || il < 0 || il >= (int32_t) slot_of.size() || slot_of[il].empty()) {
            return false;
        }
        int32_t & s = slot_of[il][e];
        if (s >= 0) {
            touch(s);
            n_wb_here++;
            return false;
        }
        int32_t v = phead[pool_of[il]];
        while (v >= 0 && stamp[v] + 1 >= call && stamp[v] != 0) {
            v = nxt[v];
        }
        if (v < 0) {
            n_wb_full++;
            return false;
        }
        if (key_of[v] >= 0) {
            slot_of[key_of[v]/n_expert][key_of[v] % n_expert] = -1;
        }
        key_of[v] = (int64_t) il*n_expert + e;
        stamp[v]  = call;
        bad[v]    = 0;
        touch(v);
        s = v;
        for (int32_t ip = 0; ip < n_parts; ++ip) {
            const part & p = parts[il][ip];
            const uint64_t a = p.off + (uint64_t) e*p.nb2;
            const uint64_t a0 = a & ~(uint64_t) (align - 1);
            uint8_t * d = base + slot_addr[v] + part_off[il][ip] + (a - a0);
            ptr[(size_t) v*n_parts + ip] = d;
            pend[(size_t) v*n_parts + ip].store(0, std::memory_order_relaxed);
            dst[ip] = d;
        }
        n_wb++;
        return true;
    }

    // store mode, at start: the hottest experts of a ranking (hottest first) read in, up to 90% of the slots, one call per
    // layer (all of a layer's reads in flight at once); the hottest end up most recently used
    size_t preload(const std::vector<std::pair<int32_t, int32_t>> & list) {
        if (base == nullptr || touch_only) {
            return 0;
        }
        const size_t k = std::min(list.size(), (size_t) n_slots*9/10);
        std::vector<std::vector<int32_t>> by_layer(parts.size());
        std::vector<int32_t> order;                 // layers by their coldest entry first
        for (size_t i = k; i-- > 0; ) {
            const auto & le = list[i];
            if (le.first < 0 || le.first >= (int32_t) parts.size() || parts[le.first].empty()) {
                continue;
            }
            if (by_layer[le.first].empty()) {
                order.push_back(le.first);
            }
            by_layer[le.first].push_back(le.second);
        }
        const size_t r0 = n_reads;
        for (int32_t il : order) {
            ensure(il, by_layer[il].data(), by_layer[il].size());
        }
        return n_reads - r0;
    }

    // the model file's pages of the experts out of the page cache: the arena is their only RAM copy (store mode)
    size_t drop_page_cache() const {
        size_t n = 0;
#ifdef __linux__
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
        for (size_t il = 0; il < parts.size(); ++il) {
            for (const part & p : parts[il]) {
                const size_t len = (size_t) n_expert*p.nb2;
                const uintptr_t a = (uintptr_t) p.map & ~(page - 1);
                const uintptr_t z = ((uintptr_t) p.map + len + page - 1) & ~(page - 1);
                madvise((void *) a, z - a, MADV_DONTNEED);
                if (p.fd >= 0) {
                    posix_fadvise(p.fd, (off_t) p.off, (off_t) len, POSIX_FADV_DONTNEED);
                }
                n += len;
            }
        }
#endif
        return n;
    }

    // the expert's tensor ip in the arena, nullptr: read it from the mapping
    const uint8_t * get(int32_t il, int32_t ip, int32_t e) const {
        if (base == nullptr || slot_of[il].empty()) {
            return nullptr;
        }
        const int32_t s = slot_of[il][e];
        return s >= 0 ? ptr[(size_t) s*n_parts + ip] : nullptr;
    }

    // get, after waiting for the part's reads (async decode reads); nullptr also when the read failed
    // no read of the expert is still running (or it is not in the arena)
    bool ready(int32_t il, int32_t e) const {
        if (base == nullptr || !pend || (size_t) il >= slot_of.size() || slot_of[il].empty() || slot_of[il][e] < 0) {
            return true;
        }
        const int32_t s = slot_of[il][e];
        for (int32_t ip = 0; ip < n_parts; ++ip) {
            if (pend[(size_t) s*n_parts + ip].load(std::memory_order_acquire) > 0) {
                return false;
            }
        }
        return true;
    }
    const uint8_t * get_ready(int32_t il, int32_t ip, int32_t e) const {
        const uint8_t * p = get(il, ip, e);
        if (p == nullptr) {
            return nullptr;
        }
        const int32_t s = slot_of[il][e];
        const std::atomic<int32_t> & c = pend[(size_t) s*n_parts + ip];
        if (c.load(std::memory_order_acquire) > 0) {
            const int64_t t0 = ggml_time_us();
            LC_SPIN_WHILE(c.load(std::memory_order_acquire) > 0);
            t_ready_us.fetch_add(ggml_time_us() - t0, std::memory_order_relaxed);
            n_ready_waits.fetch_add(1, std::memory_order_relaxed);
        }
        return bad[s] ? nullptr : p;
    }

    // failed reads of the last async call: their slots emptied (after all its reads are done)
    void clear_failed(std::vector<int32_t> & fl) {
        for (int32_t v : fl) {
            if (bad[v] && key_of[v] >= 0) {
                n_fail++;
                slot_of[key_of[v]/n_expert][key_of[v] % n_expert] = -1;
                key_of[v] = -1;
                stamp[v]  = 0;
            }
        }
        fl.clear();
    }

    // a decode call: the experts of layer il the uploads and the CPU will read; the missing ones are read before it returns
    void ensure(int32_t il, const int32_t * es, size_t n, int32_t il2 = -1, const int32_t * es2 = nullptr, size_t n2 = 0) {
        if (pred_il == il) {
            for (size_t i = 0; i < n; ++i) {
                const bool hit = std::find(pred_last.begin(), pred_last.end(), es[i]) != pred_last.end();
                n_pred_used += hit;
                n_pred_miss += !touch_only && !hit && (size_t) il < slot_of.size() && !slot_of[il].empty() && slot_of[il][es[i]] < 0;
            }
            n_pred_calls++;
        }
        pred_il = -1;
        if ((base == nullptr && !touch_only) || slot_of[il].empty() || (n == 0 && n2 == 0)) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        if (no_wait && bulk && done.load(std::memory_order_acquire) < jobs.size()) {
            // a shadow pass's read-ahead (touch_bulk) is still running: it holds this layer's misses too (most of them), and
            // waiting for it here would stall the real pass; the readers fault on the rest
            n_bulk_skip++;
            return;
        }
        bulk = false;
        bool held = false;   // the previous reads may still run: this call only has hits and leaves jobs alone
        const bool pred_store = !touch_only && n2 > 0 && il2 >= 0 && (size_t) il2 < slot_of.size() && !slot_of[il2].empty();
        if (!touch_only && !filled_prev.empty()) {
            // the previous async call's reads (its experts were mostly read by now: the uploads and the CPU job waited); with
            // store prediction (LLAMA_MOE_ARENA_PRED) only when this call posts reads: a predicted read still running is waited
            // for by its reader (get_ready), and a slot is written again only after a later barrier
            bool post = !pred_store;
            for (size_t i = 0; i < n && !post; ++i) {
                post = slot_of[il][es[i]] < 0;
            }
            for (size_t i = 0; i < n2 && !post && pred_store; ++i) {
                post = slot_of[il2][es2[i]] < 0;
            }
            if (post) {
                LC_SPIN_WHILE(done.load(std::memory_order_acquire) < jobs.size());
                clear_failed(filled_prev);
            }
            held = !post;
        }
        if (no_wait) {
            // the readers may still touch the previous layer's
            LC_SPIN_WHILE(done.load(std::memory_order_acquire) < jobs.size());
        }
        call++;
        n_calls++;
        if (trace) {
            // LLAMA_MOE_ARENA_TRACE=<path>: each call's experts, int32 (il << 16 | e) + 1, negated for a prompt call, 0 ends a call
            for (size_t i = 0; i < n; ++i) {
                const int32_t v = ((il << 16 | es[i]) + 1) * (cold_now ? -1 : 1);
                fwrite(&v, 4, 1, trace);
            }
            const int32_t z = 0;
            fwrite(&z, 4, 1, trace);
        }
        if (!held) {
            jobs.clear();
        }
        std::vector<int32_t> filled;
        auto touch_expert = [&](int32_t l, int32_t e) {
            for (int32_t ip = 0; ip < n_parts; ++ip) {
                const part & p = parts[l][ip];
                const uint8_t * src = p.map + (size_t) e*p.nb2;
                for (size_t o = 0; o < p.nb2; o += chunk_size) {
                    jobs.push_back({ p.fd, p.off + (uint64_t) e*p.nb2 + o, std::min(chunk_size, p.nb2 - o), nullptr, -1, src + o });
                }
            }
        };
        for (size_t i = 0; i < n && touch_only; ++i) {
            touch_expert(il, es[i]);
            n_reads++;
        }
        if (touch_only && n2 > 0 && il2 >= 0 && !parts[il2].empty()) {
            pred_il = il2;
            pred_last.assign(es2, es2 + n2);
            for (size_t i = 0; i < n2; ++i) {
                touch_expert(il2, es2[i]);
            }
            n_pred += n2;
        }
        // fill_one(il, e) for the store path: below for this call's experts, then the next layer's predicted ones
        auto fill_one = [&](int32_t lf, int32_t e) -> bool {
            int32_t & s = slot_of[lf][e];
            // the least recently used slot that this and the previous call do not use (only these are at the tail)
            int32_t v = phead[pool_of[lf]];
            while (v >= 0 && stamp[v] + 1 >= call && stamp[v] != 0) {
                v = nxt[v];
            }
            if (v < 0) {
                n_full++;
                return false;
            }
            if (key_of[v] >= 0) {
                slot_of[key_of[v]/n_expert][key_of[v] % n_expert] = -1;
            }
            key_of[v] = (int64_t) lf*n_expert + e;
            stamp[v]  = call;
            bad[v]    = 0;
            if (cold_now) {
                to_head(v);
            } else {
                touch(v);
            }
            s = v;
            filled.push_back(v);
            for (int32_t ip = 0; ip < n_parts; ++ip) {
                const part & p = parts[lf][ip];
                const uint64_t a = p.off + (uint64_t) e*p.nb2;
                const uint64_t a0 = a & ~(uint64_t) (align - 1);
                const uint64_t a1 = GGML_PAD(a + p.nb2 + pad_after, align);
                uint8_t * dst = base + slot_addr[v] + part_off[lf][ip];
                ptr[(size_t) v*n_parts + ip] = dst + (a - a0);
                const int32_t pi = v*n_parts + ip;
                pend[pi].store((int32_t) ((a1 - a0 + chunk_size - 1)/chunk_size), std::memory_order_relaxed);
                for (uint64_t o = a0; o < a1; o += chunk_size) {
                    jobs.push_back({ p.fd, o, (size_t) std::min<uint64_t>(chunk_size, a1 - o), dst + (o - a0), v, nullptr, pi });
                }
                bytes += (double) (a1 - a0);
            }
            return true;
        };
        for (size_t i = 0; i < n && !touch_only; ++i) {
            const int32_t e = es[i];
            int32_t & s = slot_of[il][e];
            if (s >= 0) {
                if (stamp[s] != call) {
                    n_hits++;
                }
                stamp[s] = call;
                if (!cold_now) {
                    touch(s);
                }
                continue;
            }
            // the least recently used slot that this and the previous call do not use (only these are at the tail)
            int32_t v = phead[pool_of[il]];
            while (v >= 0 && stamp[v] + 1 >= call && stamp[v] != 0) {
                v = nxt[v];
            }
            if (v < 0) {
                n_full++;
                continue;
            }
            if (key_of[v] >= 0) {
                slot_of[key_of[v]/n_expert][key_of[v] % n_expert] = -1;
            }
            key_of[v] = (int64_t) il*n_expert + e;
            stamp[v]  = call;
            bad[v]    = 0;
            if (cold_now) {
                to_head(v);
            } else {
                touch(v);
            }
            s = v;
            filled.push_back(v);
            for (int32_t ip = 0; ip < n_parts; ++ip) {
                const part & p = parts[il][ip];
                const uint64_t a = p.off + (uint64_t) e*p.nb2;
                const uint64_t a0 = a & ~(uint64_t) (align - 1);
                const uint64_t a1 = GGML_PAD(a + p.nb2 + pad_after, align);
                uint8_t * dst = base + slot_addr[v] + part_off[il][ip];
                ptr[(size_t) v*n_parts + ip] = dst + (a - a0);
                const int32_t pi = v*n_parts + ip;
                pend[pi].store((int32_t) ((a1 - a0 + chunk_size - 1)/chunk_size), std::memory_order_relaxed);
                for (uint64_t o = a0; o < a1; o += chunk_size) {
                    jobs.push_back({ p.fd, o, (size_t) std::min<uint64_t>(chunk_size, a1 - o), dst + (o - a0), v, nullptr, pi });
                }
                bytes += (double) (a1 - a0);
            }
            n_reads++;
        }
        if (pred_store && async_reads && !cold_now) {
            // LLAMA_MOE_ARENA_PRED: the next layer's predicted experts that are in neither VRAM nor the arena, read after this
            // call's (the readers take the chunks in order), protected from eviction for one call like this call's experts
            pred_il = il2;
            pred_last.clear();
            for (size_t i = 0; i < n2; ++i) {
                if (slot_of[il2][es2[i]] < 0 && fill_one(il2, es2[i])) {
                    pred_last.push_back(es2[i]);
                    n_pred++;
                }
            }
        }
        if (held) {
            GGML_ASSERT(filled.empty());
            t_us += ggml_time_us() - t0;
            return;
        }
        if (!jobs.empty()) {
            if (touch_only) {
                batch_begin();
            }
            next.store(0, std::memory_order_relaxed);
            done.store(0, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(mtx);
                gen++;
            }
            cv.notify_all();
            if (no_wait) {
                t_us += ggml_time_us() - t0;
                return;
            }
            if (async_reads && !cold_now) {
                filled_prev = std::move(filled);
                t_us += ggml_time_us() - t0;
                return;
            }
            work();
            LC_SPIN_WHILE(done.load(std::memory_order_acquire) < jobs.size());
            for (int32_t v : filled) {
                if (bad[v]) {
                    n_fail++;
                    slot_of[key_of[v]/n_expert][key_of[v] % n_expert] = -1;
                    key_of[v] = -1;
                    stamp[v]  = 0;
                }
            }
        }
        t_us += ggml_time_us() - t0;
    }

    // touch-only, no-wait: post the reads of several layers' experts as one batch (a GPU-only shadow pass, in layer order)
    void touch_bulk(const std::vector<std::pair<int32_t, std::vector<int32_t>>> & lst) {
        if (!touch_only || !no_wait || lst.empty()) {
            return;
        }
        LC_SPIN_WHILE(done.load(std::memory_order_acquire) < jobs.size());
        jobs.clear();
        for (const auto & le : lst) {
            if (le.first < 0 || parts[le.first].empty()) {
                continue;
            }
            for (int32_t e : le.second) {
                for (int32_t ip = 0; ip < n_parts; ++ip) {
                    const part & p = parts[le.first][ip];
                    const uint8_t * src = p.map + (size_t) e*p.nb2;
                    for (size_t o = 0; o < p.nb2; o += chunk_size) {
                        jobs.push_back({ p.fd, p.off + (uint64_t) e*p.nb2 + o, std::min(chunk_size, p.nb2 - o), nullptr, -1, src + o });
                    }
                }
                n_reads++;
            }
        }
        if (jobs.empty()) {
            return;
        }
        bulk = true;
        n_bulk++;
        batch_begin();
        next.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mtx);
            gen++;
        }
        cv.notify_all();
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

// tandem.cpp FP4 hot set: the hot tensors of model layer il are the cache's layer n_layer + il (their own group)
// (LLAMA_VQ2_HOT=0: the graph never runs the hot pass, so the cache has no hot layers either)
static bool llama_moe_cache_has_hot(const llama_model & model) {
    static const bool k0 = getenv("LLAMA_VQ2_HOT") && atoll(getenv("LLAMA_VQ2_HOT")) == 0;
    if (k0) {
        return false;
    }
    for (const llama_layer & l : model.layers) {
        if (l.ffn_gate_exps_hot != nullptr) {
            return true;
        }
    }
    return false;
}

// Inkling's extra cache slots share the core weights. Only the physical layers own experts.
static size_t llama_moe_cache_n_model_layers(const llama_model & model) {
    if (model.arch == LLM_ARCH_INKLING2_LOOP) {
        return static_cast<const llama_model_inkling2_loop &>(model).n_layer_phys();
    }
    return model.layers.size();
}

static std::vector<ggml_tensor *> llama_moe_cache_experts_of(const llama_model & model, size_t il) {
    const size_t n = llama_moe_cache_n_model_layers(model);
    if (il < n) {
        return llama_moe_cache_layer_experts(model.layers[il]);
    }
    const llama_layer & l = model.layers[il - n];
    if (l.ffn_gate_exps_hot == nullptr) {
        return {};
    }
    return { l.ffn_gate_exps_hot, l.ffn_up_exps_hot, l.ffn_down_exps_hot };
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

// the pinned RAM an auto-sized arena may take: MemAvailable, less the CMA region and a reserve (the server's prompt cache, host
// compute buffers, the OS). Pinned (long-term) pages cannot live in CMA, but MemAvailable counts it: kernel 7.0 shows ~7% of RAM
// there with CmaTotal 0 (pcbox1 128 GB: 9.0 GiB; a 120 GiB arena was OOM-killed with 9 GiB "free"). CmaFree changes as pinning
// migrates pages out, so the region itself (the per-zone "cma" count of /proc/zoneinfo) is taken when larger.
static size_t arena_auto_room(size_t & cma, size_t & rsv) {
    cma = rsv = 0;
#ifndef __linux__
    return 0;
#else
    size_t avail = 0, cma_free = 0;
    std::ifstream mi("/proc/meminfo");
    for (std::string k; mi >> k; ) {
        size_t v = 0;
        std::string unit;
        mi >> v >> unit;
        if (k == "MemAvailable:") {
            avail = v << 10;
        } else if (k == "CmaFree:") {
            cma_free = v << 10;
        }
    }
    size_t cma_region = 0;
    std::ifstream zi("/proc/zoneinfo");
    for (std::string k; zi >> k; ) {
        if (k == "cma") {
            size_t n = 0;
            if (zi >> n) {
                cma_region += n * (size_t) sysconf(_SC_PAGESIZE);
            } else {
                zi.clear();
            }
        }
    }
    cma = std::max(cma_free, cma_region);
    avail = avail > cma ? avail - cma : 0;
    // a cgroup v2 memory limit (systemd scope, Docker/Podman -m): MemAvailable is the host's, so also cap by the limit minus
    // what the cgroup holds that the kernel cannot drop (memory.current without its file pages); else the fill gets OOM-killed
    {
        std::ifstream cg("/proc/self/cgroup");
        for (std::string line; std::getline(cg, line); ) {
            if (line.rfind("0::", 0) != 0) {
                continue;
            }
            const std::string dir = "/sys/fs/cgroup" + (line.size() > 3 && line.substr(3) != "/" ? line.substr(3) : std::string());
            std::ifstream fmax(dir + "/memory.max"), fcur(dir + "/memory.current"), fst(dir + "/memory.stat");
            std::string smax;
            size_t cur = 0, file = 0;
            if (fmax >> smax && smax != "max" && fcur >> cur) {
                for (std::string k; fst >> k; ) {
                    size_t v = 0;
                    fst >> v;
                    if (k == "file") {
                        file = v;
                    }
                }
                const size_t lim  = std::stoull(smax);
                const size_t used = cur > file ? cur - file : 0;
                avail = std::min(avail, lim > used ? lim - used : 0);
            }
        }
    }
    // layer-major prompts (the context's rule, or the user, set LLAMA_LAYER_MAJOR): 1 GiB more, the server's own memory grows
    // with a long prompt (MTP stash and batches, checkpoints) and was swapped out beside a full arena (pcbox 32 GB, Qwen3.8 IQ3_S
    // + MTP, 16k: 22-25 s with ~4 GB swapped each way; 3.5 GiB 17.6 s, decode -3%, the arena 1 GiB smaller; 4.5 GiB 14.7 s, -6%)
    const char * lm = getenv("LLAMA_LAYER_MAJOR");
    const bool lm_on = lm && atoi(lm) != 0;
    rsv = getenv("LLAMA_MOE_ARENA_RESERVE_MIB") ? (size_t) atoll(getenv("LLAMA_MOE_ARENA_RESERVE_MIB")) << 20
                                                : ((size_t) 2 << 30) + llama_moe_ram_limit()/64 + (lm_on ? (size_t) 1 << 30 : 0);
    return avail > rsv ? avail - rsv : 0;
#endif
}

bool llama_moe_mapped_tight(const llama_model & model, size_t host) {
#ifdef __linux__
    if (model.exps_host_copy || host == 0) {
        return false;
    }
    bool mapped = false;
    for (const auto & ly : model.layers) {
        for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
            mapped = mapped || (t && t->buffer && strcmp(ggml_backend_buffer_name(t->buffer), "CPU_Mapped") == 0);
        }
    }
    if (!mapped) {
        return false;
    }
    const size_t ram = llama_moe_ram_limit();
    size_t cma = 0, rsv = 0;
    const size_t room = arena_auto_room(cma, rsv);
    return ram > 0 && room > 0 && host + ((size_t) 2 << 30) + ram/16 > std::min(ram, room + rsv);
#else
    (void) model; (void) host;
    return false;
#endif
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_act   = 0;              // KV on demand: slots [n_act, n_slots) unmapped (given to the KV cache)
        std::vector<size_t> od_end;       // KV on demand: per bank, the end of its mapped low region (bytes from the bank start)
        moe_cache_lru lru;
    };

    // slot lending (llama_moe_cache::flex_release): the banks of every group live in one VMM buffer (ggml-cuda), each bank at a
    // chunk-aligned offset; the largest group lends the physical memory under its last slots [lend_keep, n_slots) to the compute
    // buffers of prompt batches (the zero slot after them stays mapped). The addresses never change: graphs stay valid
    using vmm_remap_t = size_t (*)(ggml_backend_buffer_t, size_t, size_t, bool);
    vmm_remap_t vmm_remap = nullptr;
    bool   od_banks = false;              // LLAMA_KV_ONDEMAND: the banks in a VMM buffer, vram_give shrinks pools for the KV cache
    size_t n_od_gives = 0, od_given = 0, n_od_evicted = 0, n_od_moved = 0;
    int32_t lend_ig = -1, lend_keep = 0;     // lend_ig >= 0: lending on (the first lending group)
    struct lend_grp { int32_t ig; int32_t keep; std::vector<size_t> off; int32_t n_lend = 0; int32_t top = 0;   // a lending group, its first lent slot, bank offsets; KV on demand: slots lent, end of the lent range
                      std::vector<size_t> end; };   // without KV on demand: per bank, the end of its mapped range in the buffer (empty: the whole bank), flex_restore
    std::vector<lend_grp> lend_grps;
    bool    lend_out = false;
    // LLAMA_MOE_LEND_REFILL=1: the experts a lend evicted (keys il*n_expert + e, per lending group) go back into the returned
    // slots at the first decode after the prompt (refill_step), not one miss at a time
    std::vector<std::vector<int32_t>> refill_keys;
    bool    refill_pending = false;
    // LLAMA_MOE_REFILL_TAIL=1 (with LLAMA_MOE_LEND_REFILL): the refill takes first the experts the last prompt batches selected
    // most (counts per layer from the prompt's tail ubatches, prompt_tail), then the evicted ones: a new prompt's reply uses
    // the prompt's experts, not the previous reply's (6 GB card, 32k prompts: decode hit ~40% in the first second after)
    std::vector<std::vector<int32_t>> tail_cnt;   // [il][e]
    std::vector<int32_t> tail_seen;               // [il] the ubatch last counted
    bool    rf_ok = false;                        // the last release allowed a refill
    // experts in a file mapping the RAM cannot hold (stream_file_ok): the refill reads all of them from the file at once, in parallel, instead of
    // one miss at a time in the next answer (LLAMA_MOE_LEND_REFILL=0: off)
    bool    rf_file = false;
    std::unique_ptr<llama_mapped_reader> rf_reader;
    size_t  n_tail_keys = 0;
    // async: a copy stream, one batch of experts per decode step; a batch's slots are published (slot map) at the next step,
    // after its event; LLAMA_MOE_LEND_REFILL=N: N experts a batch (1: 64)
    ggml_backend_t       rf_backend = nullptr;
    ggml_backend_event_t rf_ev      = nullptr;
    struct rf_item { int32_t ig, il, e, sl, k; };
    std::vector<rf_item> rf_inflight;
    size_t  rf_grp = 0, rf_pos = 0;
    size_t  n_refilled = 0, refill_bytes = 0;
    double  refill_us = 0.0;
    size_t  flex_bytes = 0, lend_bytes = 0;
    ggml_context_ptr bank_ctx;
    ggml_backend_buffer_ptr bank_buf;
    std::vector<size_t> lend_off;            // [ip] the lending group's bank offsets in bank_buf
    size_t  n_flex_release = 0, n_flex_back = 0, n_flex_evicted = 0;
    size_t  n_lend_hot_moved = 0, n_lend_hot_evicted = 0;   // LLAMA_MOE_LEND_HOT
    size_t  n_restore_short = 0, restore_short_bytes = 0;     // flex_restore: lent slots left with the KV cache
    double  lend_hot_us = 0.0;
    bool    fill_all = false;                // store mode: the fill placed every expert in VRAM or the arena
    size_t  flex_need = 0;                  // the least lending that still works (0: all of flex_bytes): the compute buffers' growth + 512 MiB
    size_t  n_od_lend_short = 0, n_od_lent_refused = 0;   // KV on demand + lending: lends short of slots, gives refused while lent
    size_t  flex_extra = 0, lend_chunk = 0;  // lent only when the experts are resident (the staging of the prompt copy overlap)
    double  flex_us = 0.0;

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        ggml_tensor * smap_dev = nullptr;   // GPU-only shadow: I32 [1, n_expert] on the device, uncached experts -> the zero slot
        ggml_tensor * shadow_ids = nullptr; // GPU-only shadow: the selected experts of the current shadow graph (an output)
        bool up_wait = false;               // LLAMA_MOE_CPU_AFTER_UP: this job waits for the call's uploads
        ggml_tensor * fmap_dev = nullptr;   // GPU fetch: I32 [1, n_expert] on the device, a slot or -(e+1) (read in place)
        int32_t fmap_row = -1;              // GPU fetch: its row of fmap_all (rows go group by group, not by layer)
        ggml_tensor * fetch_ids = nullptr;  // GPU fetch: the selected experts of the current decode graph (an output)

        // hybrid mode
        ggml_tensor * up = nullptr, * gate = nullptr, * down = nullptr, * gate_up = nullptr; // host experts
        ggml_tensor * cpu_out = nullptr;    // F32 [n_embd, max_batch] in host memory, added to the MoE output on the device
        ggml_tensor * x_dev = nullptr;      // expert input of the current graph [n_embd, n_tokens], nullptr: not hybrid
        ggml_tensor * w_dev = nullptr;      // router weights of the current graph [1, n_expert_used, n_tokens]
        ggml_tensor * mg_ids = nullptr;     // FP4 hot set, a hot layer: its lookup ids, read back by the cold layer's lookup
        bool          hm = false;           // FP4 hot set, single-token decode: this lookup writes the split's masks (host_masks)
        ggml_tensor * hm_dev = nullptr;     // a hot layer, I32 [n_expert_used] on the device: its per-pair slots (hot_slots)
        bool pre_ok = false;                // a hot layer: the cold lookup read its ids (x, w) for this ubatch
        std::vector<int32_t> pre_ids;
        llama_moe_cache::act_type act = llama_moe_cache::ACT_NONE;
        float limit = 0.0f;
        // expert biases (gpt-oss), F32 [rows, n_expert] in host memory, nullptr: none; bias_ok false: a bias the CPU cannot read
        const ggml_tensor * b_up = nullptr, * b_gate = nullptr, * b_down = nullptr, * b_gate_up = nullptr;
        bool bias_ok = true;
        std::vector<int32_t> map_dev;       // slot map as uploaded: the CPU's experts read the zero slot
        ggml_tensor * map_pin = nullptr;    // I32 [n_expert] in host memory, the copy of map_dev that is uploaded
        ggml_tensor * flag    = nullptr;    // I32 [4] in pinned memory, flag mode: see ggml_host_add
        // late pass (LLAMA_MOE_LATE): device slots and weights of the late experts [K*8], their pinned staging, the device flag the
        // copy stream bumps after the layer's late uploads (read by ggml_host_add's wait), its counter
        ggml_tensor * l_slots = nullptr, * l_w = nullptr, * l_slots_pin = nullptr, * l_w_pin = nullptr, * l_flag = nullptr;
        uint32_t l_seq = 0;
        bool late_graph = false;            // a graph built the late pass for this layer (late_barrier)
        ggml_tensor * db_out = nullptr;     // doorbell mode: the graph being built reads this layer's slots from this op (or nullptr)
        std::vector<float> x, w, out;       // host copies of the input and weights, the CPU's output
        std::vector<int32_t> cpu_experts;   // missed experts of the current ubatch that the CPU computes
        std::vector<int32_t> ids;           // selected experts of the current ubatch
        bool planned = false;               // the slot map callback ran in hybrid mode for the current ubatch
        int64_t t_start = 0;                // when the CPU job was started
        int64_t t_job   = 0;                // how long it ran (us)
        ggml_tensor * db = nullptr;         // doorbell mode: the control block (struct ggml_moe_db and its arrays) in pinned memory
        // prefill share: the expert input, router weights and selected experts of the current large-batch graph (p_x nullptr: none)
        ggml_tensor * p_x = nullptr, * p_w = nullptr;
        const ggml_tensor * p_ids = nullptr;
        ggml_tensor * p_pred = nullptr;     // the next layer's experts guessed by this large-batch graph (next_router), or nullptr
        ggml_tensor * pf_flag = nullptr;    // I32 [4 + pf_max] in pinned memory, the flag of the host_add of the prefill share, then which rows it adds
        bool pf_job = false;                // the CPU job of this layer is a prefill one: it reads pf_x and writes pf_out in place
        int64_t pf_ntok = 0;                // its tokens
        bool pf_x_wait = false;             // its input is still on the way (pf_be)
        ggml_tensor * la_pred = nullptr;    // lookahead: the predicted experts of the next layer [la_k, n_tokens] in the current graph
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    size_t n_cpu_experts = 0; // hybrid: missed experts computed by the CPU
    bool   flag_mode = false; // hybrid: the GPU reads the CPU's output from pinned memory after a flag (see hybrid_add)
    size_t n_flag_waits = 0, n_flag_timeouts = 0;
    size_t n_flag_timeouts_logged = 0;
    // the GPU gave up waiting 2 s for the CPU's share (its output is then wrong for that layer): say so when it happens
    // (1st, 2nd, 4th, 8th, ...), not only at exit
    void flag_timeouts_check(int32_t il) {
        if (n_flag_timeouts > n_flag_timeouts_logged) {
            if (n_flag_timeouts >= 2*n_flag_timeouts_logged) {
                LLAMA_LOG_WARN("llama_moe_cache: the GPU waited over 2 s for the CPU's experts (layer %d), %zu times so far\n", il, n_flag_timeouts);
            }
            n_flag_timeouts_logged = n_flag_timeouts;
        }
    }
    double t_flag_wait_us = 0.0;
    size_t n_cpu_pairs   = 0; // hybrid: (token, expert) pairs computed by the CPU
    double t_cpu_us      = 0.0;
    // hybrid timers (host, us): sync for the ids, uploads, between the slot map and cpu_out copies, waiting for the CPU
    double t_sync_us = 0.0, t_upload_us = 0.0, t_gap_us = 0.0, t_wait_us = 0.0;
    // plan+uploads split (hybrid calls): plan, read-ahead posting, waiting for the CPU worker, the copies; the probe
    // (LLAMA_MOE_UPLOAD_PROBE=1, mincore, not counted in the times) counts the uploaded pages not in RAM when the copy starts
    double t_up_plan_us = 0.0, t_up_ensure_us = 0.0, t_up_wait_us = 0.0, t_up_copy_us = 0.0;
    size_t up_bytes = 0, up_pages = 0, up_pages_out = 0;
    const bool up_probe = getenv("LLAMA_MOE_UPLOAD_PROBE") && atoi(getenv("LLAMA_MOE_UPLOAD_PROBE")) != 0;
#ifdef __linux__
    const bool up_order = getenv("LLAMA_MOE_UPLOAD_ORDER") && atoi(getenv("LLAMA_MOE_UPLOAD_ORDER")) != 0;
#else
    const bool up_order = false;   // needs mincore
#endif
    size_t n_up_late = 0;
    std::vector<uint8_t> up_late;
    // LLAMA_MOE_FETCHK=1 (test build, off): the hybrid uploads are copied by Strata's fetch_blobs kernel (SMs read the pinned
    // experts) instead of one DMA copy per piece. fk_ring: pinned lists, FK_RING calls x 4 tensors x (src, dst2) + counts
    int  fk_mode = -1;   // -1 not decided, 0 off, 1 on
    using fk_fn_t = void (*)(ggml_backend_t, const unsigned long long *, const int32_t *, void *, size_t, const unsigned long long *);
    fk_fn_t fk_fn = nullptr;
    ggml_backend_buffer_ptr fk_buf;
    uint8_t * fk_base = nullptr;
    int  fk_slot = 0, fk_nmax = 0;
    static constexpr int FK_RING = 16, FK_TENS = 4;
    uint64_t n_fk_calls = 0, n_fk_blobs = 0;
#ifdef __linux__
    std::vector<unsigned char> mc_vec;
    // all pages of [p, p + n) in RAM
    bool pages_resident(const uint8_t * p, size_t n) {
        static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
        const uintptr_t b = (uintptr_t) p & ~(page - 1);
        const size_t np = ((uintptr_t) p + n - b + page - 1)/page;
        mc_vec.resize(np);
        if (mincore((void *) b, np*page, mc_vec.data()) != 0) {
            return true;
        }
        for (unsigned char c : mc_vec) {
            if (!(c & 1)) {
                return false;
            }
        }
        return true;
    }
#endif
    int64_t t_planned = 0;
    size_t n_hybrid_calls = 0;

    // hybrid mode
    bool   hybrid = false;
    bool    has_hot = false;          // FP4 hot set: layers n_model_layers.. hold the hot tensors (own CPU share per cache layer)
    int32_t n_model_layers = 0;
    int32_t n_main_layers = INT32_MAX;   // without the MTP layers
    std::vector<std::vector<uint8_t>> excl;   // [il][e] (cold layers of a hot set): experts the hot pass computes, never uploaded
    std::vector<std::vector<int32_t>> hot_of; // [il][e] (cold layers): the hot rank of expert e, n_hot if not hot (single split)
    double hybrid_share = 0.0; // share of the misses uploaded
    int32_t tail_rank   = 0;   // LLAMA_MOE_TAIL_SKIP: skip missed experts that every token routes at this rank or lower (approximate)
    size_t  n_tail_skip = 0;   // (layer, expert) misses skipped
    std::vector<int32_t> tail_skipped;
    // LLAMA_MOE_CPU=auto: the share follows the measured balance, so that the CPU's experts end when the GPU reaches cpu_out:
    // every window of layer calls, the share goes up a step if the GPU mostly waited for the CPU, down if the CPU mostly idled
    bool   hybrid_auto = false;
    double ctl_wait_us = 0.0, ctl_idle_us = 0.0;
    int    ctl_calls = 0;
    int    ctl_window = 768; // layer calls (16 tokens of a 48-layer model)
    size_t n_share_changes = 0;
    // share rule (default in auto mode; LLAMA_MOE_SHARE_RULE=0 off, =<k> the factor): the share follows Strata's rule L/(L + k*R) (k 2.25 by default; Strata uses 1.85) instead of the waits:
    // L the host-to-device link (GB/s, probed at start), R the CPU's rate on missed experts (expert bytes / the job's wall
    // time per expert, measured). Uploads and the CPU read the same RAM, so sending more over the link slows the CPU;
    // the wait-based controller does not see that and overshoots (4 GiB, asrok: auto 0.25 120.8 tok/s, fixed 0.20 129.7)
    bool   share_rule = false;
    // k 2.25 (2026-11-09, Qwen3.8 IQ3_S W1 n=40): pcbox1 78.4/78.1 vs 76.3/76.1 at 1.85 (share 0.25 vs 0.30), cfl1 64.8/64.1 vs 64.2/64.2
    // k 1.2 (2026-11-24, after the flag-mode CPU path; the GPU spun 255 us per layer waiting for the CPU at 0.30): pcbox 5070 Ti
    // 64 GB Qwen3.8 IQ3_S 79.7/80.1 vs 74.7/74.9 (share 0.50 vs 0.30), pcbox1 5090 128 GB 190.3/194.4 vs 190.1/190.3, DS4.1
    // IQ2_XS 64 GB and Maya-XS 128 GB the same. But fresh-install cells 2026-11-26 lost on IQ4_XS, Maya-S and 32 GB (-3..-7%);
    // with the saved tuner, 2.25 fresh/second run: Qwen IQ3_S 76.6/79.7 (1.2: 79.2/79.9), IQ4_XS 50.6/50.5 (48.7/50.5), Maya-S
    // 9.16/9.42 (8.80/8.96) -> k back to 2.25, the tuner finds Qwen's +0.1. share_max (LLAMA_MOE_SHARE_MAX): the rule's ceiling
    double rule_k = 2.25, link_gbs = 0.0, expert_bytes = 0.0;
    double share_max = getenv("LLAMA_MOE_SHARE_MAX") ? std::clamp(atof(getenv("LLAMA_MOE_SHARE_MAX")), 0.1, 0.95) : 0.60;
    double rule_t_cpu = 0.0;
    size_t rule_n_cpu = 0;
    double rule_R_last = 0.0;
    float  fr_auto_mg = 0.0f;      // fetch rule margin set from the measured costs (share_update)
    double fr_auto_ratio = 0.0;
    double fr_R_slow = 0.0;
    int    n_fr_auto = 0;
    double rule_R_ema  = 0.0;  // v0.5.2: the rule uses a smoothed CPU rate (one window swung 11-20 GB/s on DS4.1 Maya-S)
    // auto mode A/B gate: the CPU path has a fixed cost per layer (reading the expert input back, a second split for cpu_out),
    // so when few experts miss it is slower than uploading them all; every so often the gate runs a probe window with the CPU
    // path off and keeps whichever was faster, by the time from the first to the last cached layer per ubatch of each size
    bool    gate_on    = true;  // the decision: CPU path on or off
    std::atomic<bool> path_on{true}; // the CPU path is on in the graphs being built (differs from gate_on in a probe window)
    int     gate_phase = 0;     // 0 hold the decision, 1 probe window (the other state), 2 comparison window (the decision)
    bool    ubatch_on  = false; // the current ubatch's graph has the CPU path
    mutable std::atomic<bool> gate_changed{false};
    int32_t il_first = -1, il_last = -1; // first and last cached layer
    int64_t t_first = 0;                 // when the current ubatch reached the first cached layer
    int64_t t_first_last = 0;            // t_first of the ubatch just timed (share tuner)
    int64_t n_tok_cur = 0;
    struct span_acc { double us[9] = {}; int n[9] = {}; };
    span_acc acc_on, acc_off;
    int     gate_count = 0;              // ubatches in the current phase
    uint64_t gate_gen = 0;                // take_graph_change's counter
    int64_t t_last_end = 0;              // the end of the last decode ubatch (il_last), for the gate's break check
    size_t  n_gate_void = 0;
    int     gate_wait  = 0;              // > 0: a probe is under way, its next pair starts after this many ubatches
    int     gate_hold  = 256;            // ubatches to stay before the next probe (doubles while the decision holds)
    static constexpr int gate_probe = 48; // ubatches per probe window and per comparison window
    static constexpr int gate_win = 12;   // the windows come in pairs of 12 + 12 ubatches; whole pairs are kept across answers
    span_acc sum_on, sum_off;            // the finished pairs of this probe
    int     gate_pairs = 0, gate_cut = 0; // finished pairs; pairs cut by an answer's end since the last finished one
    double  gate_ref[9] = {};            // mean span of the decision's state by ubatch size
    size_t  n_gate_short = 0;            // probes ended early
    size_t  n_gate_probes = 0, n_gate_off = 0, n_ubatch_on = 0, n_ubatch_off = 0;
    // share tuner (on by default since v0.5.1, LLAMA_MOE_SHARE_TUNE=0 off; first tried opt-in: no gain in W1 n=40 on pcbox1 75.8/74.6 vs
    // 75.8/74.7 off, cfl1 -1.3%): the rule's factor fits some boxes and not others
    // (pcbox1 14600K: rule 0.30, best fixed 0.20 by 2.6%; cfl1 i7-8700: rule 0.30 best). While the gate holds the CPU path
    // on, the tuner runs the share at rule + offset + {-0.1, 0, +0.1} in interleaved blocks of tune_block ubatches, compares
    // the mean ubatch span per size, and moves the offset 0.1 toward the fastest arm when it wins by tune_margin
    bool    share_tune  = false;         // set true in the constructor (LLAMA_MOE_SHARE_TUNE)
    double  share_off   = 0.0;           // offset on the rule's share, from the tuner
    double  tune_delta  = 0.0;           // the current arm's delta
    int     tune_arm    = 1, tune_count = 0, tune_cycles = 0;
    int     tune_hold   = 128;           // ubatches between trials (doubles while the offset holds)
    bool    tune_active = false;
    span_acc acc_arm[3];
    static constexpr int    tune_block  = 8;   // ubatches per arm block
    static constexpr int    tune_ncycle = 16;  // arm cycles per trial (3*8*16 = 384 ubatches)
    static constexpr double tune_margin = 0.01;
    size_t  n_tune_trials = 0, n_tune_moves = 0;
    // a move needs two trials of evidence (one trial moved back and forth on DS4.1 128 GB: spans differ 3-7% at
    // random); the offset is saved per setup (model, GPUs, cache size, RAM, threads) in tune_file and the next start begins
    // there with rare trials (LLAMA_MOE_TUNE_FILE=<path>, =0 no file; default $XDG_CACHE_HOME/tandem/share-tune.tsv, Windows %LOCALAPPDATA%\\tandem)
    // v0.5.2 stability (fresh runs of one binary: 0 to 4 moves, IQ4_XS 46-50.6 tok/s): the rule's share is held during a trial
    // (it moved under the arms: 194 changes in one run), arms are compared cycle by cycle (paired, so drift cancels) and a win
    // must beat 2 standard errors as well as tune_margin; a move back to the previous offset needs 3, and after two reversals
    // the run stops trying (the saved offset stays). One trial's standard error is about 4% (Qwen3.8 64 GB), so the evidence
    // is pooled over the trials since the last move: +0.1 won every trial there by 5-16% and never moved trial by trial
    struct tune_sample { uint8_t arm, cycle, n; float us; };
    std::vector<tune_sample> tune_samples;
    int         tune_last_dir = 0, tune_reversals = 0;
    std::vector<float> tune_ev[3]; // per-cycle log ratios of arms 0 and 2 over the base, pooled over the trials since the last move
    std::string tune_file, tune_key;
    bool        tune_from_file = false;
    // exclusive store mode keeps the CPU path in the graphs when the gate is off (only that path copies VRAM victims back to
    // the arena; the plain upload path lost them, pcbox1 32 GB gate starting off: 50-56 tok/s vs 145): off = every miss uploaded
    bool store_gate_path() const { return arena_store && arena_excl && hybrid_auto; }
    double cur_share() const {
        if (store_gate_path() && !path_on) {
            return 1.0;
        }
        if (!hybrid_auto && hybrid_share >= 1.0) {
            return 1.0; // LLAMA_MOE_CPU=1 or the arena fill: every miss uploaded, the CPU computes none
        }
        return std::clamp(hybrid_share + share_off + tune_delta, 0.05, 0.95);
    }
    // default: one less than the physical cores this process may run on (LLAMA_MOE_CPU_THREADS overrides); was hardware threads
    // / 2 - 1, which halved CPUs without SMT (Core Ultra, E-cores) and ignored a container's cpuset
    int     n_threads = std::max(1, llama_moe_cpu_limit(moe_physical_cores()) - 1);
    int64_t n_embd = 0;
    ggml_backend_ptr cpu_backend;
    std::unordered_map<const ggml_tensor *, int32_t> layer_of_out; // cpu_out -> layer
    std::vector<int32_t> pair_tok;  // CPU pairs of a layer: token, router weight index
    std::vector<int32_t> pair_wi;

    // the CPU's experts are computed by a worker thread, started before the uploads (which block the host when they read
    // pageable memory) and joined by the copy of cpu_out; it spins between jobs to wake up quickly
    // CPU graphs by number of pairs; all cached layers have experts of the same shape and type, so a graph is reused for any
    // layer by pointing its mul_mat_id nodes at that layer's experts
    struct cpu_graph {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * x = nullptr, * sel = nullptr, * y = nullptr;
        ggml_tensor * mm_gate_up = nullptr, * mm_up = nullptr, * mm_gate = nullptr, * mm_down = nullptr;
        llama_moe_cache::act_type act = llama_moe_cache::ACT_NONE;
        float limit = 0.0f;
    };
    std::unordered_map<int64_t, cpu_graph> cpu_graphs;

    // CPU expert kernel (default; LLAMA_MOE_CPU_KERNEL=ggml uses the ggml graph above): the worker and n_threads - 1 helpers
    // split each job by (expert, row block), with the weights of an expert read once for all of its tokens; the helpers spin
    // between jobs and sleep after a long idle time
    bool use_kernel = true;
    std::vector<std::thread> helpers;
    std::atomic<uint64_t> pool_epoch{0};
    std::atomic<int>      pool_done{0};
    std::atomic<int>      pool_next{0};
    std::atomic<bool>     pool_exit{false};
    std::function<void(int)> pool_fn;
    // LLAMA_MOE_CPU_GUEST=1: the main thread helps with the CPU job while it would otherwise spin in the device sync for the
    // next router (the GPU waits for this job anyway); pool_active marks a phase guests may join, guest_in counts guests in it
    bool guest = false;
    std::atomic<bool> pool_active{false};
    std::atomic<int>  guest_in{0};
    size_t n_guest_items = 0;
    struct kexpert { int32_t e; int32_t p0, p1; };     // an expert and its pairs [p0, p1) in pair order
    std::vector<kexpert> kexperts;
    // LLAMA_MOE_CPU_READY_FIRST=1 (store mode, decode): the gate/up items of the experts whose arena reads are done run first,
    // the ones still read from the drive last (same bits: each item writes its own pairs' activations; down keeps expert order)
    std::vector<int32_t> kord;
    const bool ready_first = getenv("LLAMA_MOE_CPU_READY_FIRST") && atoi(getenv("LLAMA_MOE_CPU_READY_FIRST")) != 0;
    size_t n_rf_jobs = 0, n_rf_late = 0;
    std::vector<int32_t> kpair_tok, kpair_wi;          // pairs sorted by expert
    std::vector<uint8_t> kxq, kaq;                      // quantized expert input (per token) and activations (per pair)
    std::vector<float>   kact;                          // activations [n_pairs, n_ff]
    std::vector<float>   kdy;                           // LLAMA_MOE_CPU_DOWN_PE: down outputs [n_pairs, n_embd]
    q2_dot_t             q2_dot = q2_dot_select();
    q2_dot4_t            q2_dot4 = q2_dot4_select(); // LLAMA_MOE_CPU_DOT4=0: one row per call
    std::vector<q2_act>  kxp, kap;                      // Q2_0 fast path: prepared expert input (per token), activations (per pair)
    std::vector<int32_t> ktok;                          // tokens with CPU pairs
    std::vector<uint8_t> kseen;
    std::vector<int32_t> kfirst, kcount;
    bool                 dot4_check = getenv("LLAMA_MOE_CPU_DOT4_CHECK") != nullptr;

    std::thread worker;
    std::atomic<int32_t> job_layer{-1};  // layer to compute, -1 idle, -2 exit
    std::mutex job_mtx;                  // job_next and the end of a job
    int32_t    job_next = -1;            // FP4 hot set: the hot layer's job, queued behind the cold layer's (merged lookup)
    size_t     n_hmask = 0;
    size_t     n_onesplit = 0;            // hot lookups done by their cold lookup (one_split)              // lookups that wrote the split's masks (host_masks)
    bool       merge_on = false;         // LLAMA_MOE_MERGE (default 1): a split layer's hot lookup reads what its cold lookup read back
    int        skip_mode = -1;           // LLAMA_MOE_SKIP (default 1): skip slots on CUDA/HIP devices (llama_moe_cache::skip_slot)
    size_t     n_merged = 0, n_queued = 0;

    // doorbell mode (LLAMA_MOE_DOORBELL=1, pinned host memory, ubatches of up to 8 tokens): the slot lookup is a device op that
    // writes the selected experts into a pinned control block and waits there; a host thread plans the layer (LRU, CPU job, uploads)
    // and answers, and the device copies the uploads itself. No split, read back or launch per layer: one graph per ubatch
    int late_k = 0;                      // LLAMA_MOE_LATE=K: the late pass's slots per token, 0 off
    std::vector<moe_cache_lru::fill> fills_late; // the current call's late uploads
    std::vector<int32_t> late_slot;      // [n_expert] the slot of a late expert, -1 none
    ggml_backend_t lt_backend = nullptr; // the late uploads' stream
    ggml_tensor * lt_ring = nullptr;     // I32 [256] pinned: the flag values the copy stream writes
    uint32_t lt_ring_i = 0;
    std::vector<ggml_tensor *> lt_zero;  // [device] F32 [n_embd*8] zeros, the barrier's addend
    size_t n_late = 0, n_late_early = 0, n_late_calls = 0;
    bool arch_q4  = false;   // Qwen4 / Qwen3.8 (LLM_ARCH_QWEN4EXP)
    bool doorbell = false;
    // LLAMA_MOE_DB_SPLIT=N (test switch, with the device plan): N spare slots per group; the device copies a share of a layer's missed
    // experts into them itself, the CPU computes the others (LLAMA_MOE_DB_SPLIT_SHARE=x: fixed share, else the measured rule)
    int32_t db_split = 0;
    size_t  n_db_split = 0;
    // doorbell background admission (LLAMA_MOE_DB_ASYNC=N, hybrid doorbell mode): the window's misses all go to the CPU (no
    // upload on the compute stream); after answering a layer the host claims LRU victims for up to N of its most-selected
    // misses and a thread copies them on a second stream, publishing each slot in the map only once its copy is done (the
    // GPU never reads a slot in flight). Victims never come from the slots answered for the running layer
    int db_async = 0;
    // LLAMA_MOE_DB_SWAP=K (doorbell mode, Basalt's adaptive tier): every miss goes to the CPU (no upload in the window);
    // routing counts per expert decay each window (LLAMA_MOE_DB_SWAP_DECAY, 0.85); at each new window the admission thread
    // swaps up to K of the most-routed non-resident experts in for the least-routed resident ones of the same slot group
    // (never a slot answered in this or the previous window), copied on the second stream and mapped after the copies
    int    db_swap = 0;
    float  sw_decay = 0.85f;     // LLAMA_MOE_DB_SWAP_DECAY
    bool   sw_decay_auto = true; // unset: 0.97 where drafts are verified and the cache is small (see sw_plan)
    int64_t sw_multi = -1000, sw_multi2 = -1000; // the last window of several tokens (drafts), and the one before it
    std::vector<std::vector<float>>   sw_cnt;     // [group][il*n_exp + e]
    std::vector<std::vector<int64_t>> sw_used;    // [group][slot]: the window that last answered the slot
    std::vector<std::vector<uint8_t>> sw_spend;   // [group][slot]: a swap copy into it is in flight
    std::mutex as_copy_mtx;                       // held by the admission thread while its copies are in flight
    // the slot layout's generation: slots lent to a prompt or given to the KV cache change it (as_drop_all, under mtx and
    // as_copy_mtx). The admission thread drops jobs planned under an older one: before the copies (their slots may be unmapped
    // or hold another expert) and before publishing
    std::atomic<uint64_t> as_gen{0};
    int64_t sw_win = 0;
    int32_t sw_last_il = -1;
    std::atomic<bool> sw_round{false};
    size_t  n_sw_rounds = 0, n_sw_swaps = 0;
    // LLAMA_MOE_DB_CE=1 (doorbell, opt-in): the host thread copies the layer's uploads with the copy engine (a second
    // backend's stream), waits for them, then answers with an empty upload list, instead of the SMs reading pinned host
    // memory in k_moe_db_upload (19.5 us per call, ~53 GB/s, blocking the compute stream; 2026-12-01 trace)
    ggml_backend_t ce_backend = nullptr;
    size_t  n_ce_calls = 0;
    double  t_ce_us = 0.0, ce_bytes = 0.0;
    ggml_backend_t as_backend = nullptr;
    std::thread as_thread;
    std::mutex as_mtx;
    std::condition_variable as_cv;
    bool as_exit = false;
    struct as_job { int32_t ig, il, e, s; };
    // LLAMA_MOE_DB_DEVPLAN=1 (with the swap tier): the device looks up the slots itself (ggml_moe_db dp_*), so a victim's old
    // expert can still be read by a layer already answered: its copy waits two windows (sw_defer: job, the window it was
    // unmapped in); an empty slot is copied at once
    bool db_devplan = false;
    std::vector<std::pair<as_job, int64_t>> sw_defer;
    size_t n_dp_calls = 0;
    std::vector<as_job> as_queue;
    std::vector<std::vector<uint8_t>> as_pend; // [group][key] a copy is queued or in flight
    size_t n_as_claimed = 0, n_as_published = 0, n_as_stale = 0;
    double t_as_copy_us = 0.0;
    static constexpr int64_t db_max_tok = 8;
    int64_t db_max_fill = 0;
    std::vector<int32_t> db_layers;
    std::thread db_thread;
    std::atomic<bool> db_exit{false};
    std::mutex mtx;                      // the LRU and the layer state: the doorbell thread and the copy callback (larger ubatches)
    size_t n_db_calls = 0, n_db_timeouts = 0;

    // lookahead prefetch (LLAMA_MOE_LOOKA=<B>, hybrid decode): at the slot map callback of layer il, a thread applies the router
    // of layer il+1 to il's expert input (the host copy read for the CPU path), takes the experts most predicted over the
    // ubatch's tokens (each token's top LLAMA_MOE_LOOKA_K, default 8) that are not cached, up to B, gives them slots and uploads
    // them on a second backend of the device (its own stream) while il runs; every later callback makes the compute stream wait
    // for those uploads first. Hash-routed layers (token id -> experts) are not predicted. Lossless: a wrong guess only costs
    // the upload and an evicted slot
    int     la_budget = 0, la_k = 8;
    // LLAMA_MOE_CPU_AFTER_UP=1 (hybrid decode): a layer's CPU job starts after that layer's uploads are done (the copy engine
    // then has the RAM bandwidth to itself; on a board whose RAM is not much faster than the link the two halve each other)
    bool    cpu_after_up = getenv("LLAMA_MOE_CPU_AFTER_UP") && atoi(getenv("LLAMA_MOE_CPU_AFTER_UP")) != 0;
    ggml_backend_event_t up_ev = nullptr;
    std::atomic<int> up_state{2};
    double  t_after_up_us = 0.0;
    size_t  n_after_up = 0;
    bool    la_all = false;                 // LLAMA_MOE_LOOKA_ALL=1: also in decode ubatches without the CPU path (gate off)
    size_t  n_la_all_jobs = 0;
    bool    la_pred_on = false;             // the graphs compute the next layer's predicted experts (lookahead or pre-read)
    // LLAMA_MOE_EARLY=1 (hybrid decode, experiment): an early copy of the next layer's most predicted uncached expert into a
    // spare slot of the group (slot 0, outside the LRU list), issued when this layer's CPU job ends (RAM idle), on its own
    // stream after this layer's uploads. If the next layer's plan uploads that expert, its fill takes the spare slot (no
    // copy) and the victim's slot becomes the spare: the cache's admissions and evictions are unchanged, only the bytes
    // arrive earlier. A wrong guess costs one copy in idle time and nothing else.
    bool    ea_on = false;
    ggml_backend_t       ea_backend = nullptr;
    ggml_backend_event_t ea_up_ev = nullptr, ea_ev = nullptr;
    std::vector<int32_t> ea_spare;          // [group] the spare slot, -1 before the first plan
    std::atomic<int>     ea_st{0};          // 0 none, 1 requested, 2 issuing, 3 issued
    int32_t ea_src = -1, ea_tl = -1, ea_e = -1, ea_g = -1;
    size_t  n_ea_req = 0, n_ea_issued = 0, n_ea_used = 0, n_ea_late = 0, n_ea_none = 0, n_ea_routed_cpu = 0;
    double  t_ea_issue_us = 0.0;
    // LLAMA_MOE_FR_PRED=B / LLAMA_MOE_FR_IDLE=X (with LLAMA_MOE_VRAM_RULE=fetch, hybrid decode): an idle-time copy queue. At a
    // layer's plan (after its slot map went to the device): up to B of the next layer's predicted experts (each token's top 8 of
    // the in-graph lookahead, most predicted first) that pass the fetch rule against that layer's least-used resident outside the
    // prediction (usage + LLAMA_MOE_FR_PBONUS, default 0), walking down the list; then up to X of this layer's experts the CPU
    // computed in this window that pass the rule against the least-used resident not routed in it. Each takes its victim's slot
    // in the cache at once (maps updated); the CPU worker copies them on a side stream right after the layer's job (RAM idle),
    // behind the layer's uploads. Every plan first makes sure the queue was issued and the compute stream waits for it.
    bool    fq_on = false;
    int     fq_pred = 0, fq_idle = 0;
    float   fq_pbonus = 0.0f;
    bool    fq_pprob  = false;   // LLAMA_MOE_FR_PPROB=1: bonus = share of the window's tokens predicting the expert (x PBONUS if set)
    ggml_backend_t       fq_backend = nullptr;
    ggml_backend_event_t fq_up_ev = nullptr, fq_ev = nullptr;
    struct fq_copy { int32_t ig, il, e, slot; };
    std::vector<fq_copy> fq_list;
    std::atomic<int>     fq_st{0};          // 0 none, 1 queued, 2 issuing, 3 issued (the compute stream has not waited yet)
    int32_t fq_src = -1;
    size_t  n_fq_pred = 0, n_fq_idle = 0, n_fq_pred_used = 0, n_fq_idle_used = 0, n_fq_self = 0, n_fq_skip = 0;
    std::vector<std::vector<uint8_t>> fq_mark;   // [group][slot] 1 prefetched, 2 idle fill, not used yet
    // LLAMA_MOE_PREREAD=1 (hybrid decode): after its job, the CPU pool reads the predicted experts of the next layer that are not
    // cached (the ones the CPU will likely compute) into its caches, using RAM bandwidth that is idle between jobs; a new job
    // stops it within one 64 KiB chunk. Lossless (only a read)
    bool    preread = false;
    // LLAMA_MOE_WILLNEED=1 (experiment, mapped experts): right after a layer's plan, madvise(MADV_WILLNEED) each missed expert
    // (the uploads and the CPU's), so the pages of a mapped file that are not in RAM are read from the drive in parallel
    // instead of one page fault at a time by the upload copy or the CPU job. Lossless (only a read)
    bool    willneed = false;
    size_t  n_wn_calls = 0, n_wn_ranges = 0;
    double  t_wn_us = 0.0;
    std::unique_ptr<moe_arena> arena;       // LLAMA_MOE_ARENA_MIB, see moe_arena
    bool arena_store = false;               // LLAMA_MOE_ARENA_MIB=auto: the arena is the experts' only RAM copy
    bool arena_excl = false;                // LLAMA_MOE_ARENA_EXCL (store mode): see moe_arena::release
    double wb_bytes = 0.0;
    // early copy-back (exclusive arena, one device; LLAMA_MOE_ARENA_EARLY=1, a release default with _EV since 2026-11-22: Maya-S
    // 128 GB 25.2 -> 29.0, DS4.1 IQ2_XS 64 GB 12.0 -> 13.4, Maya-S 64 GB 8.6 -> 9.4 tok/s; alone, before EV: pcbox DS4.1 64 GB 10.20/10.09 vs 10.47/10.17
    // tok/s without, no gain): after a layer's uploads, the group's next
    // LRU victims that the arena lacks are copied back on a second stream (wb_backend) while the GPU computes, so the evictions
    // find them in RAM and the compute stream copies nothing back (DS4.1, 9 MiB experts: the inline copy-back, in the
    // uploads' stream order, took the layer's sync from 929 to 1660 us). Every reader of the arena syncs wb_backend first
    ggml_backend_t wb_backend = nullptr;
    size_t n_wb_early = 0;
    double wb_early_bytes = 0.0;
    // LLAMA_MOE_ARENA_EARLY_EV=1 (with EARLY=1): no host wait for the copy-backs where only the GPU reads the arena (every miss
    // uploaded): the compute stream waits for them on an event before its uploads, and the copy-backs wait for the uploads
    // (both directions at once share the host RAM bandwidth: pcbox1 DDR4 uploads 1113 -> 1598 ms, copy-backs 804 -> 1368 ms per 5 s)
    bool wb_ev_mode = false;
    ggml_backend_event_t wb_ev = nullptr, wbup_ev = nullptr;
    size_t n_wb_gpu_waits = 0;
    void wb_sync(ggml_backend_t gpu_waiter = nullptr) {
        if (!wb_backend) {
            return;
        }
        if (wb_ev_mode && gpu_waiter != nullptr && wb_ev != nullptr) {
            ggml_backend_event_wait(gpu_waiter, wb_ev);
            n_wb_gpu_waits++;
            return;
        }
        ggml_backend_synchronize(wb_backend);
    }
    // only the GPU reads the arena in this call: every miss is uploaded, no shadow pass
    bool gpu_only_arena(bool hyb) const { return !shadow && (!hyb || cur_share() >= 1.0); }
    bool excl_verify = getenv("LLAMA_MOE_ARENA_EXCL_VERIFY") && atoi(getenv("LLAMA_MOE_ARENA_EXCL_VERIFY")) != 0;
    std::vector<std::pair<int32_t, int32_t>> wb_last;   // excl_verify: the last call's copied back experts
    ggml_backend_buffer_ptr arena_buf;
    std::vector<int32_t> arena_need, arena_pred;
    int fault_pred = 0;                     // LLAMA_MOE_FAULT_PRED=K (with the no-wait fault threads): see moe_arena::ensure
    // LLAMA_MOE_ARENA_PRED=K (store mode, async reads): each decode call also reads up to K predicted experts of the next layer
    // that are in neither VRAM nor the arena, after the call's own (the in-graph lookahead predictor, as for FAULT_PRED)
    bool arena_pred_on = false;
    // LLAMA_MOE_FAULT_THREADS unset: the fault threads are made when the host experts that are not in VRAM are over half the
    // RAM, and used while the process takes many major page faults (fault_check); LLAMA_MOE_FAULT_AUTO=0: never
    bool    fault_auto = false, fault_pred_auto = false, fault_on = false;
    // LLAMA_MOE_ARENA_MIB unset: store mode (auto size, async reads, exclusive) when the host experts not in VRAM are over
    // 85% of the RAM (pcbox 32 GB Qwen3.8 IQ3_S: 34.1 / 35.1 vs 29.0 / 28.3 tok/s, 41% fewer SSD bytes); LLAMA_MOE_STORE_AUTO=0: never
    bool    store_auto = false;
    // LLAMA_MOE_COLD=1 (off by default): after an expert is uploaded from the mapping, its pages are marked MADV_COLD, so the
    // page cache drops them first. Slower: pcbox 30G cgroup 18.6 -> 14.3-15.2 tok/s, 20-40% more SSD reads (the VRAM cache
    // evicts and uploads them again soon after)
    bool    cold_on = false;
    size_t  n_cold = 0;
    // set_shadow: the current decode is a shadow pass; experts kept (in RAM, computed by the CPU) and left out (read for later)
    bool    shadow = false;
    size_t  n_shadow_calls = 0, n_shadow_kept = 0, n_shadow_dropped = 0, n_shadow_cut = 0;
    // LLAMA_MOE_SHADOW=2: GPU-only shadow pass, one graph without the per-layer callbacks: the experts not in VRAM read the zero
    // slot through a slot map on the device; after the pass the selected experts that are not RAM-resident are read ahead
    bool    shadow_gpu_mode = false, shadow_gpu = false;

    // LLAMA_MOE_GPU_FETCH=1 (one CUDA device, every expert in registered (pinned, mapped) host memory, decode ubatches of up to
    // 8 tokens): the decode graph has no per-layer split. Each layer's slot map lives on the device; an expert that is not
    // cached maps to -(e+1) and the MMVQ kernels read it in place from host memory. Before each ubatch the host reads the
    // previous decode graph's selected experts, updates the LRU, admits LLAMA_MOE_FETCH_SHARE (default 0.5) of the misses
    // (most used first) with copies on a second stream, and uploads the maps: an expert still being copied keeps reading in
    // place, an evicted one at once; the copies are published at the next ubatch (its stream waits for them). Lossless.
    bool    fetch_mode = false, fetch = false, fetch_armed = false;
    int64_t fetch_max = 0;                                  // the largest decode ubatch the fetch graphs take (MMVQ's limit)
    double  fetch_share = 0.5;
    ggml_tensor * fmap_all = nullptr;
    ggml_backend_t fb_backend = nullptr;
    ggml_backend_event_t fb_event = nullptr, fe_event = nullptr;
    struct fb_round { ggml_backend_event_t ev = nullptr; std::vector<std::pair<int32_t, int32_t>> slots; };
    std::deque<fb_round> fb_rounds;                         // admissions queued, not yet published (oldest first)
    std::vector<ggml_backend_event_t> fb_free_ev;
    std::vector<std::vector<uint8_t>> fb_pend;              // [group][slot] copies in flight
    std::vector<int64_t> fb_ids_n;
    std::thread fh_thread;
    std::atomic<int>  fh_job{0};
    std::atomic<bool> fh_busy{false};
    double  t_fetch_end_us = 0.0, t_fetch_helper_us = 0.0;
    // LLAMA_MOE_INPLACE=N (hybrid split path, one CUDA device, experts in registered host memory, decode ubatches up to MMVQ's
    // limit): per layer the N most-routed misses the CPU would compute are read in place from pinned host memory by the MMVQ
    // kernels (slot map -(e+1)), with no copy into a slot (Strata's ADAPT_FETCH shape). LLAMA_MOE_INPLACE_SHARE=s overrides the
    // upload share on those ubatches (0: no admissions, a static cache). Prototype 2026-12-06
    int32_t inplace_n = 0;
    double  inplace_share = -1.0;
    int64_t inplace_max = 0;
    size_t  n_inplace = 0, n_inplace_calls = 0;
    std::vector<int32_t> ip_experts, ip_cnt;
    std::vector<int32_t> fb_ids, fb_rest;
    ggml_backend_buffer_ptr fb_pin_buf;                     // pinned: the maps as uploaded, then the selected experts as read
    int32_t * fb_map_pin = nullptr, * fb_ids_pin = nullptr;
    std::vector<size_t> fb_ids_off;
    std::vector<moe_cache_lru::fill> fb_fills;
    size_t  n_fetch_ubatches = 0, n_fetch_admitted = 0, n_fetch_inplace = 0;
    double  t_fetch_us = 0.0;
    size_t  n_shadow_ram = 0;
    std::vector<int32_t> shadow_drop;
    // whether expert e of a layer is in RAM: the first, middle and last page of each of its tensors (mincore)
    bool expert_resident(const layer & l, int32_t e) const {
#ifdef __linux__
        static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
        for (const ggml_tensor * w : l.experts) {
            const uintptr_t b = (uintptr_t) w->data + (uintptr_t) e*w->nb[2];
            for (const uintptr_t a : { b, b + w->nb[2]/2, b + w->nb[2] - 1 }) {
                unsigned char v = 0;
                if (mincore((void *) (a & ~(page - 1)), page, &v) == 0 && !(v & 1)) {
                    return false;
                }
            }
        }
#else
        GGML_UNUSED(l); GGML_UNUSED(e);
#endif
        return true;
    }
    int64_t fault_t0 = 0;
    long    fault_maj0 = 0;
    size_t  n_fault_switch = 0;
    double  t_fault_us = 0.0, t_fault_on_us = 0.0;
    // every 0.5 s: on above 500 major faults per second, off below 100 (fits in RAM: under 10; 32 GB for 78 GiB: thousands)
    void fault_check() {
#ifdef __linux__
        const int64_t now = ggml_time_us();
        if (now - fault_t0 < 500000) {
            return;
        }
        rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        if (fault_t0 > 0) {
            const double rate = (ru.ru_majflt - fault_maj0)*1e6/(now - fault_t0);
            t_fault_us += now - fault_t0;
            if (fault_on) {
                t_fault_on_us += now - fault_t0;
            }
            const bool on = fault_on ? rate > 100 : rate > 500;
            if (on != fault_on) {
                fault_on = on;
                n_fault_switch++;
                LLAMA_LOG_DEBUG("llama_moe_cache: fault threads %s (%.0f major faults/s)\n", on ? "on" : "off", rate);
            }
        }
        fault_t0   = now;
        fault_maj0 = ru.ru_majflt;
#endif
    }
    // an expert tensor of layer il from the arena, else from the model mapping
    const uint8_t * expert_data(const layer & l, int32_t il, const ggml_tensor * w, int32_t e) const {
        if (arena && (!l.pf_job || arena_store)) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                if (l.experts[ip] == w) {
                    if (const uint8_t * p = arena->get_ready(il, (int32_t) ip, e)) {
                        return p;
                    }
                    break;
                }
            }
        }
        return (const uint8_t *) w->data + (size_t) e*w->nb[2];
    }
    std::vector<std::pair<const uint8_t *, size_t>> pr_chunks; // set by the callback before it posts the job
    std::atomic<bool> pr_ready{false};
    uint32_t db_pred_off = 0;
    size_t  pr_chunk = 65536;               // pre-read piece: a new job stops the read within one (doorbell: 16 KiB, LLAMA_MOE_PREREAD_CHUNK)               // doorbell: the predicted ids' place in each layer's block
    int     pr_top = 4;                     // doorbell pre-read: each token's best ranks read (LLAMA_MOE_PREREAD_TOP)
    int     pr_cap = 4;                     // doorbell pre-read: at most this many experts per layer (LLAMA_MOE_PREREAD_MAX)
    std::vector<std::vector<int32_t>> pr_pred_of; // per layer: the experts pre-read for it (used counting)
    size_t  n_pr_used = 0, n_pr_cpu = 0;    // pre-read experts the layer's job then computed; experts its jobs computed
    std::atomic<bool> pr_running{false}, pr_stop{false};
    size_t  n_pr_jobs = 0, n_pr_aborted = 0, n_pr_experts = 0;
    double  pr_bytes = 0.0, t_pr_us = 0.0;
    volatile uint64_t pr_sink = 0;
    ggml_backend_t la_backend = nullptr;
    ggml_backend_event_t la_event = nullptr;
    std::vector<ggml_tensor *> la_gi;       // [layer] router weights of the layer (on the device), nullptr: not predicted
    std::vector<ggml_tensor *> la_bi;       // [layer] its selection bias, may be nullptr
    std::vector<uint8_t> la_hash;           // [layer] hash-routed
    uint32_t la_gating = 0;
    std::thread la_thread;
    std::atomic<int32_t> la_job{-1};        // target layer of the posted job, -1 none, -2 exit
    std::atomic<bool>    la_busy{false};    // a job is posted or running
    std::atomic<bool>    la_cancel{false};  // the next callback came before the job reached its slots: drop it
    bool    la_pending = false;             // uploads issued on la_backend that the compute stream has not waited for
    int32_t la_src = -1;                    // the layer whose callback posted the job (its slots are not evicted)
    std::vector<int32_t> la_ids;            // the job's predicted experts [n_tok, la_k], computed in the graph
    ggml_tensor * rb_la = nullptr;          // pinned read back of the predictions
    std::vector<std::vector<int32_t>> la_mark; // [group][slot] key+1 of a prefetched expert not used yet, 0 none
    // LLAMA_MOE_LOOKA_LAZY (default on): the compute stream waits for the prefetch uploads only when a layer reads or refills a
    // slot that is still being written, so the uploads may overlap more than one layer
    bool la_lazy = true;
    std::vector<std::vector<uint8_t>> la_pend; // [group][slot] written by uploads the compute stream has not waited for
    std::vector<std::pair<int32_t, int32_t>> la_pend_list;
    size_t n_la_joins = 0;
    size_t n_la_jobs = 0, n_la_issued = 0, n_la_useful = 0, n_la_skipped = 0, n_la_cancelled = 0;
    double t_la_us = 0.0, t_la_wait_us = 0.0;

    // prefill share (LLAMA_MOE_PREFILL_CPU=auto, or a fixed share 0..1; needs hybrid flag mode): ubatches of 33 to pf_max tokens
    // take the large-batch path, which uploads every expert they use that is not in the cache. Here, as with Strata's
    // STRATA_PREFILL_CPU_SHARE, the CPU computes a share of those experts, the ones fewest tokens use (at most pf_maxt), so they
    // are not uploaded: on the device their pairs are pointed at an uploaded expert the token does not use, with router weight 0
    // (MMQ needs distinct experts per token), and the GPU adds the CPU's output after the layer's experts (host_add).
    // auto: share = g/(c + g), c the CPU's time per expert, g the GPU's time per uploaded expert, both measured per layer
    bool    pf = false;
    double  pf_fixed = -1.0;
    int64_t pf_max = 1024;
    int32_t pf_maxt = 8;
    int32_t pf_maxt_used = 64;          // batches that stage the experts they use (stream_copy_used): the row limit and the share of the missed experts
    double  pf_share_used = 0.5;
    bool    pf_link_busy = false;       // the current layer's copies ahead were not done when its routing was
    double  pf_c_us = 20.0, pf_g_us = 72.0;
    bool    pf_measured = false;
    ggml_tensor * pf_out = nullptr, * pf_x = nullptr, * pf_w = nullptr; // pinned: the CPU's output, read backs of x and w
    int32_t pf_prev_il = -1;            // the previous layer of the current ubatch that had a prefill CPU job
    int64_t pf_prev_t0 = 0, pf_prev_ncpu = 0, pf_prev_ngpu = 0;
    size_t  n_pf_layers = 0, n_pf_cpu = 0, n_pf_stream = 0, n_pf_pairs = 0, n_pf_mismatch = 0, n_pf_touch = 0;
    bool    pf_touch = true;            // LLAMA_MOE_PREFILL_TOUCH (see prefill_plan)
    int64_t pf_arena_us = 0;            // store mode: the last prefill_arena's read time
    int32_t pf_read_il = -1;            // prefill_read got this layer's w and queued its x on pf_be
    ggml_backend_ptr pf_be;             // the stream of those copies
    std::vector<ggml_tensor *> pf_gi;   // [layer] router weights usable on the previous layer's expert input (next_router), or nullptr
    double  t_pf_job_us = 0.0, t_pf_wait_us = 0.0, t_pf_plan_us = 0.0;
    std::vector<int32_t> pf_cnt;
    std::vector<uint8_t> pf_on_cpu;
    // CPU job phases (us, summed): wake (job posted to worker start), prep (pairs, input quantization), A (gate/up), A2, B (down), post
    double t_ph[6] = {};
    // LLAMA_MOE_LAYER_PROF=1 (measurement): the decode CPU job per layer index: phases (wake, prep, A, A2, B), experts, calls
    std::vector<std::array<double, 7>> lprof;
    double t_hot[2] = {}; size_t n_hot = 0;
    // LLAMA_MOE_HOT_SAVE=<path>: at exit, one line "layer expert calls" per expert the decode plans selected, most calls first:
    // the hot list for LLAMA_MOE_HOT_LIST (collect it with the prompts the box will serve)
    std::string hot_save;
    std::vector<uint64_t> hot_count;
    int32_t hot_n_expert = 0;

    void save_hot() const {
        FILE * f = fopen(hot_save.c_str(), "w");
        if (f == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: hot list: cannot write %s\n", hot_save.c_str());
            return;
        }
        std::vector<size_t> order;
        for (size_t k = 0; k < hot_count.size(); ++k) {
            if (hot_count[k] > 0) {
                order.push_back(k);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return hot_count[a] > hot_count[b]; });
        for (size_t k : order) {
            fprintf(f, "%zu %zu %llu\n", k / hot_n_expert, k % hot_n_expert, (unsigned long long) hot_count[k]);
        }
        fclose(f);
        LLAMA_LOG_INFO("llama_moe_cache: hot list: %zu experts written to %s\n", order.size(), hot_save.c_str());
    }

    // LLAMA_MOE_HOT_LIST=<path> (a LLAMA_MOE_HOT_SAVE file): read the hottest host experts into RAM (the page cache of the
    // mapped model), up to LLAMA_MOE_HOT_WARM_MIB or by default MemAvailable less 8 GiB, by 16 threads (MADV_WILLNEED, then
    // one read per page). The page cache still decides what stays afterwards; this only moves the first requests' reads from
    // the SSD to the time before them, like a hot RAM store does. By default in the background, hottest first, and only while
    // no ubatch has used the cache for 300 ms (the server is ready at once and requests keep the drive); LLAMA_MOE_HOT_SYNC=1:
    // at load, coldest first (if RAM runs short the kernel drops those before the hottest)
    std::thread hot_thread;
    std::atomic<bool> hot_stop{false};
    std::atomic<int64_t> hot_busy_us{0};   // the last cache callback

    // LLAMA_MOE_HOT_LIST (LLAMA_MOE_HOT_VRAM=0: off): at start, each group's empty cache slots take its hottest experts of the
    // list, placed coldest first so that the hottest are the most recently used (Strata pre-fills its slots from a shipped
    // profile): the first requests start from a warm cache instead of an empty one
    void fill_hot(const char * path) {
        std::ifstream f(path);
        std::vector<std::vector<std::pair<int32_t, int32_t>>> sel(groups.size());
        for (long long il, e, n; f >> il >> e >> n; ) {
            if (il < 0 || il >= (long long) layers.size() || layers[il].ig < 0 || e < 0 || e >= layers[il].slot_map->ne[1]) {
                continue;
            }
            auto & s = sel[layers[il].ig];
            if ((int32_t) s.size() < groups[layers[il].ig].n_slots) {
                s.push_back({ (int32_t) il, (int32_t) e });
            }
        }
        const int64_t t0 = ggml_time_us();
        size_t n = 0, bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            for (auto it = sel[ig].rbegin(); it != sel[ig].rend(); ++it) {
                const auto [il, e] = *it;
                int32_t * map = g.lru.slot_map[il];
                const int32_t s = g.lru.head;
                if (map == nullptr || map[e] >= 0 || s < 0 || g.lru.key_of[s] >= 0) {
                    continue;
                }
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t nb2 = l.experts[ip]->nb[2];
                    ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) l.experts[ip]->data + (size_t) e*nb2, (size_t) s*nb2, nb2);
                    bytes += nb2;
                }
                g.lru.key_of[s] = il*g.lru.n_expert + e;
                map[e] = s;
                g.lru.touch(s);
                n++;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: hot list: %zu experts (%.2f GiB) placed in the VRAM cache in %.1f s from %s\n",
            n, bytes/1073741824.0, (ggml_time_us() - t0)/1e6, path);
    }

    // store mode, at start (LLAMA_MOE_ARENA_FILL=0: off): when the VRAM cache and the arena together hold every expert, each
    // group's empty VRAM slots take an even share of its layers' experts and the arena reads the rest (Strata reads the
    // complement of its GPU cache into RAM at load). Exclusive mode keeps it that way (a VRAM victim goes back to the arena,
    // an upload frees its arena slot): decode and prompts read nothing from the SSD. pcbox1 32 GB + RTX 5090, Qwen3.8 IQ3_S:
    // filling by misses read 93 GB in a 16-question run. Returns false when the experts do not fit (nothing is placed).
    bool fill_complement() {
        if (!arena_store || !arena || arena->base == nullptr || (getenv("LLAMA_MOE_ARENA_FILL") && atoi(getenv("LLAMA_MOE_ARENA_FILL")) == 0)) {
            return false;
        }
        const int64_t t0 = ggml_time_us();
        const size_t n_pool = arena->pool_size.size();
        std::vector<int64_t> pool_free(n_pool, 0), pool_need(n_pool, 0);
        for (int32_t v = 0; v < arena->n_slots; ++v) {
            pool_free[arena->pool_of_slot[v]] += arena->key_of[v] < 0;
        }
        for (int64_t & f : pool_free) {
            f -= std::max<int64_t>(16, f/100);      // slack: VRAM victims copied back, the slots of the protected calls
        }
        std::vector<std::vector<int32_t>> to_vram(layers.size()), to_arena(layers.size());
        size_t n_all = 0, n_vram = 0;
        for (const group & g : groups) {
            int32_t n_free = 0;
            for (int32_t v = 0; v < g.n_slots; ++v) {
                n_free += g.lru.key_of[v] < 0;
            }
            const int32_t nl = (int32_t) g.layers.size();
            for (int32_t k = 0; k < nl; ++k) {
                const int32_t il = g.layers[k];
                const int32_t * map = g.lru.slot_map[il];
                if (map == nullptr) {
                    continue;
                }
                int32_t q = n_free/nl + (k < n_free % nl);
                const int32_t ne = (int32_t) layers[il].slot_map->ne[1];
                const int32_t ip = arena->pool_of[il];
                if (ip < 0 && il >= n_main_layers && il < n_model_layers) {
                    continue;                       // the MTP layer's own copy (see the arena's setup)
                }
                for (int32_t e = 0; e < ne; ++e) {
                    n_all++;
                    if (map[e] >= 0) {
                        n_vram++;
                    } else if (q > 0) {
                        to_vram[il].push_back(e);
                        q--;
                    } else if (ip >= 0 && arena->slot_of[il][e] < 0) {
                        to_arena[il].push_back(e);
                        pool_need[ip]++;
                    } else if (ip < 0) {
                        return false;               // a layer the arena does not hold
                    }
                }
            }
        }
        // a pool a few slots short (<= 3% of its need) is trimmed, one expert per layer round-robin, so the fill still holds all but
        // those (they stay on the SSD, read on a miss); before, one pool 8 short of 262 dropped the whole fill (pcbox1 32 GB + 5090,
        // Qwen3.8: a 16k prompt read 578 GiB from the SSD instead of nothing)
        size_t n_left = 0;
        for (size_t ip = 0; ip < n_pool; ++ip) {
            if (pool_need[ip] <= pool_free[ip]) {
                continue;
            }
            const int64_t over = pool_need[ip] - std::max<int64_t>(0, pool_free[ip]);
            if (over*100 > pool_need[ip]*3 || (getenv("LLAMA_MOE_ARENA_FILL_PART") && atoi(getenv("LLAMA_MOE_ARENA_FILL_PART")) == 0)) {
                LLAMA_LOG_INFO("llama_moe_cache: arena fill: the experts do not fit (pool %zu: %lld more needed, %lld free); filled by misses\n",
                    ip, (long long) pool_need[ip], (long long) pool_free[ip]);
                return false;
            }
            for (int64_t k = over; k > 0; ) {
                const int64_t k0 = k;
                for (size_t il = 0; il < layers.size() && k > 0; ++il) {
                    if (arena->pool_of[il] == (int32_t) ip && !to_arena[il].empty()) {
                        to_arena[il].pop_back();
                        k--;
                    }
                }
                if (k == k0) {
                    break;
                }
            }
            pool_need[ip] -= over;
            n_left += over;
        }
        // the VRAM share is staged through the arena's (pinned) slots, a layer at a time: O_DIRECT reads at the drive's rate and
        // DMA uploads (through the mapping: ~1.1 GB/s of page faults on pcbox1); the slots are released after the uploads
        auto wait_reads = [&] {
            lc_spin_watch sw("arena->done < arena->jobs.size()", __LINE__);
            while (arena->done.load(std::memory_order_acquire) < arena->jobs.size()) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                sw.tick();
            }
        };
        size_t nv = 0, bv = 0;
        for (group & g : groups) {
            for (int32_t il : g.layers) {
                int32_t * map = g.lru.slot_map[il];
                const layer & l = layers[il];
                if (!to_vram[il].empty()) {
                    arena->ensure(il, to_vram[il].data(), to_vram[il].size());
                    wait_reads();
                }
                for (int32_t e : to_vram[il]) {
                    const int32_t v = g.lru.head;
                    if (map == nullptr || v < 0 || g.lru.key_of[v] >= 0) {
                        break;
                    }
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const size_t nb2 = l.experts[ip]->nb[2];
                        const uint8_t * src = arena->get_ready(il, (int32_t) ip, e);
                        ggml_backend_tensor_set(g.banks[ip], src ? src : (const uint8_t *) l.experts[ip]->data + (size_t) e*nb2, (size_t) v*nb2, nb2);
                        bv += nb2;
                    }
                    arena->release(il, e);
                    g.lru.key_of[v] = il*g.lru.n_expert + e;
                    map[e] = v;
                    g.lru.touch(v);
                    nv++;
                }
            }
        }
        const double t1 = (ggml_time_us() - t0)/1e6;
        const double b0 = arena->bytes;
        size_t na = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!to_arena[il].empty()) {
                arena->ensure((int32_t) il, to_arena[il].data(), to_arena[il].size());
                na += to_arena[il].size();
            }
        }
        wait_reads();
        const double t2 = (ggml_time_us() - t0)/1e6;
        fill_all = n_left == 0;
        if (n_left == 0) {
            LLAMA_LOG_INFO("llama_moe_cache: arena fill: all %zu experts held: %zu in VRAM before, %zu placed in VRAM (%.1f GiB, %.1f s), %zu read into the arena (%.1f GiB, %.1f s); nothing left on the SSD\n",
                n_all, n_vram, nv, bv/1073741824.0, t1, na, (arena->bytes - b0)/1073741824.0, t2 - t1);
        } else {
            LLAMA_LOG_INFO("llama_moe_cache: arena fill: %zu of %zu experts held: %zu in VRAM before, %zu placed in VRAM (%.1f GiB, %.1f s), %zu read into the arena (%.1f GiB, %.1f s); %zu left on the SSD (the arena was short)\n",
                n_all - n_left, n_all, n_vram, nv, bv/1073741824.0, t1, na, (arena->bytes - b0)/1073741824.0, t2 - t1, n_left);
        }
        arena->n_reads = arena->n_hits = arena->n_calls = 0;
        arena->bytes = arena->t_us = 0.0;
        // the auto share stays after a complete fill (pcbox 5070 Ti PCIe 4 + 64 GB, Qwen3.8 IQ4_XS: 44.6 / 45.0 tok/s, share 0.35,
        // vs every miss uploaded 25.0 / 24.6; pcbox1 5090 PCIe 5 in a 31G cgroup, Qwen3.8 IQ3_S: 144.6 / 149.6 vs 146.1 / 147.8);
        // LLAMA_MOE_FILL_UPLOAD=1: upload every miss (the v0.4.0 behaviour)
        static const bool fill_upload = getenv("LLAMA_MOE_FILL_UPLOAD") && atoi(getenv("LLAMA_MOE_FILL_UPLOAD")) != 0;
        if (hybrid_auto && fill_upload) {
            // every miss is in pinned RAM, as with LLAMA_MOE_PIN_EXPS, where the gate settles on GPU-only: upload every miss
            // (LLAMA_MOE_CPU=1). Not the gate's off state: graphs without the CPU path take the plain upload path, which
            // does not copy VRAM victims back (exclusive mode), so they fell back to the SSD and the gate saw GPU-only lose
            // (pcbox1 32 GB + 5090: LLAMA_MOE_CPU=1 143 / 145 tok/s, auto 104, gate starting off 50-56)
            hybrid_auto  = false;
            hybrid_share = 1.0;
            LLAMA_LOG_INFO("llama_moe_cache: arena fill: every miss is uploaded from pinned RAM (as LLAMA_MOE_CPU=1)\n");
        }
        return true;
    }

    void warm_hot(const char * path, bool sync) {
        std::ifstream f(path);
        std::vector<std::pair<int32_t, int32_t>> list;
        for (long long il, e, n; f >> il >> e >> n; ) {
            if (il >= 0 && il < (long long) layers.size() && layers[il].ig >= 0 && e >= 0 && e < layers[il].slot_map->ne[1]) {
                list.push_back({ (int32_t) il, (int32_t) e });
            }
        }
        if (list.empty()) {
            LLAMA_LOG_WARN("llama_moe_cache: hot list: no experts of this model in %s\n", path);
            return;
        }
        size_t budget = 0;
        if (const char * b = getenv("LLAMA_MOE_HOT_WARM_MIB")) {
            budget = (size_t) atoll(b) << 20;
        } else {
            std::ifstream mi("/proc/meminfo");
            std::string k;
            size_t v = 0;
            while (mi >> k >> v) {
                if (k == "MemAvailable:") {
                    budget = v << 10;
                    break;
                }
                std::getline(mi, k);
            }
            const size_t lim = llama_moe_ram_limit();
            if (lim > 0) {
                budget = std::min(budget, lim);
            }
            budget = budget > (8ull << 30) ? budget - (8ull << 30) : 0;
        }
        size_t n = 0, bytes = 0;
        for (; n < list.size(); ++n) {
            size_t b = 0;
            for (const ggml_tensor * t : layers[list[n].first].experts) {
                b += t->nb[2];
            }
            if (bytes + b > budget) {
                break;
            }
            bytes += b;
        }
        if (sync) {
            std::reverse(list.begin(), list.begin() + n);
        }
        const size_t page = 4096;
        std::atomic<int64_t> t_wait{0};
        const int64_t t0 = ggml_time_us();
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 16; ++i) {
            th.emplace_back([&] {
                uint64_t sink = 0;
                for (size_t j; !hot_stop.load(std::memory_order_relaxed) && (j = next.fetch_add(1)) < n; ) {
                    if (!sync) {
                        const int64_t w0 = ggml_time_us();
                        while (!hot_stop.load(std::memory_order_relaxed) && ggml_time_us() - hot_busy_us.load(std::memory_order_relaxed) < 300000) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }
                        t_wait.fetch_add(ggml_time_us() - w0, std::memory_order_relaxed);
                    }
                    for (const ggml_tensor * t : layers[list[j].first].experts) {
                        const uint8_t * p = (const uint8_t *) t->data + (size_t) list[j].second*t->nb[2];
                        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (page - 1);
                        const uintptr_t z = (uintptr_t) p + t->nb[2];
#ifdef __linux__
                        madvise((void *) a, z - a, MADV_WILLNEED);
#endif
                        for (uintptr_t q = a; q < z; q += page) {
                            sink += *(const volatile uint8_t *) std::max(q, (uintptr_t) p);
                        }
                    }
                }
                GGML_UNUSED(sink);
            });
        }
        for (auto & t : th) {
            t.join();
        }
        const double dt = (ggml_time_us() - t0)/1e6;
        LLAMA_LOG_INFO("llama_moe_cache: hot list: %zu of %zu experts (%.1f GiB of %.1f GiB budget) read into RAM in %.1f s (%.2f GB/s)%s%s from %s\n",
            n, list.size(), bytes/1073741824.0, budget/1073741824.0, dt, bytes/1e9/std::max(dt, 1e-3),
            sync ? "" : format(" in the background, %.1f thread-s paused for requests", t_wait.load()/1e6).c_str(),
            hot_stop.load() ? " (stopped at exit)" : "", path);
    }

    // LLAMA_MOE_STATS_FILE=<path>: about once a second (at a cache callback) a JSON line of cumulative counters, for profiles
    FILE * stats_f = nullptr;
    int64_t stats_t = 0;
    void stats_tick() {
        const int64_t now = ggml_time_us();
        hot_busy_us.store(now, std::memory_order_relaxed);
        if (stats_f == nullptr || now - stats_t < 1000000) {
            return;
        }
        stats_t = now;
        const double t_wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();   // portable (no clock_gettime on MSVC)
        fprintf(stats_f, "{\"t\": %.3f, \"cpu_job_us\": %.0f, \"cpu_pairs\": %zu, \"cpu_experts\": %zu, \"up_bytes\": %zu, \"copy_bytes\": %zu, "
            "\"hits\": %zu, \"misses\": %zu, \"flag_wait_us\": %.0f, \"la_issued\": %zu, \"pf_job_us\": %.0f, \"pf_cpu\": %zu, \"share\": %.3f, "
            "\"calls\": %zu, \"sync_us\": %.0f, \"plan_us\": %.0f}\n",
            t_wall, t_cpu_us + t_pf_job_us, n_cpu_pairs + n_pf_pairs, n_cpu_experts + n_pf_cpu,
            stats_small.bytes + stats_large.bytes, stats_copy.bytes, stats_small.hits, stats_small.misses, t_flag_wait_us + t_pf_wait_us,
            n_la_issued, t_pf_job_us, n_pf_cpu, hybrid_share, n_hybrid_calls, t_sync_us, t_upload_us);
        fflush(stats_f);
    } // LLAMA_MOE_CPU_HOT_TEST: phases A..B cold, then hot
    size_t n_ph = 0;
    size_t n_ph_kexp = 0;   // (layer job, expert) groups of CPU pairs: n_cpu_pairs / n_ph_kexp = tokens per expert
    size_t n_ph_mt   = 0;   // of those, the groups the multi-token i-quant kernels took (2+ tokens)
    double t_db_us = 0.0, t_db_gpu_wait_us = 0.0;
    std::atomic<bool>    job_done{true};

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_tensor * rb_ids = nullptr, * rb_x = nullptr, * rb_w = nullptr; // pinned staging of the read backs of the slot map callback
    ggml_tensor * rb_ids2 = nullptr, * rb_w2 = nullptr;                // the hot layer's, read by the cold lookup (merged lookup)
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size,
            const std::map<ggml_backend_dev_t, size_t> & dev_budget, size_t flex_size_req = 0, size_t flex_extra_req = 0, size_t flex_need_req = 0) :
            n_expert_used(model.hparams.n_expert_used_max()), has_hot(llama_moe_cache_has_hot(model)),
            n_model_layers((int32_t) llama_moe_cache_n_model_layers(model)), layers(n_model_layers*(has_hot ? 2 : 1)) {
        arch_q4 = model.arch == LLM_ARCH_QWEN4EXP;
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < layers.size(); ++il) {
            auto experts = llama_moe_cache_experts_of(model, il);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il % n_model_layers); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }
        // FP4 hot set: the cold layers never upload the experts their hot pass computes (rank < K, LLAMA_VQ2_HOT as the graph)
        if (has_hot) {
            excl.resize(layers.size());
            static const int64_t k_env = getenv("LLAMA_VQ2_HOT") ? atoll(getenv("LLAMA_VQ2_HOT")) : -1;
            size_t n_ex = 0;
            for (int32_t il = 0; il < n_model_layers; ++il) {
                const llama_layer & ml = model.layers[il];
                if (ml.ffn_hot_rank == nullptr || ml.ffn_gate_exps_hot == nullptr || ml.ffn_hot_rank->data == nullptr) {
                    continue;   // no data: a model loaded without allocation (the -fit estimate)
                }
                const int64_t n_hot = ml.ffn_gate_exps_hot->ne[2];
                const int64_t k = k_env < 0 ? n_hot : std::min(k_env, n_hot);
                std::vector<float> rank(ggml_nelements(ml.ffn_hot_rank));
                ggml_backend_tensor_get(ml.ffn_hot_rank, rank.data(), 0, ggml_nbytes(ml.ffn_hot_rank));
                excl[il].assign(rank.size(), 0);
                for (size_t e = 0; e < rank.size(); ++e) {
                    excl[il][e] = rank[e] < (float) k - 0.5f;
                    n_ex += excl[il][e];
                }
                hot_of.resize(layers.size());
                hot_of[il].assign(rank.size(), (int32_t) n_hot);
                for (size_t e = 0; e < rank.size(); ++e) {
                    if (excl[il][e]) {
                        hot_of[il][e] = (int32_t) std::lround(rank[e]);
                    }
                }
                // its hot layer: the ranks >= K are never computed, n_hot is a cold pair's id (host masks)
                if (il + n_model_layers < (int32_t) excl.size()) {
                    excl[il + n_model_layers].assign(n_hot + 1, 0);
                    for (int64_t r = k; r <= n_hot; ++r) {
                        excl[il + n_model_layers][r] = 1;
                    }
                }
            }
            LLAMA_LOG_INFO("%s: FP4 hot set: %zu hot experts over %d layers computed from MXFP4 (cache layers %d..)\n",
                __func__, n_ex, n_model_layers, n_model_layers);
            // one sync per split layer in decode: the cold lookup reads the hot pass's ids and weights too (epyc, VQ2 K=64: the
            // second sync per layer drained the GPU between the passes); LLAMA_MOE_MERGE=0: each pass syncs at its own lookup
            merge_on = !getenv("LLAMA_MOE_MERGE") || atoi(getenv("LLAMA_MOE_MERGE")) != 0;
        }
        // the gate times a token from the first to the last cached main layer: the MTP layers (a shared draft cache) run only in
        // the draft context, so a span ending there never completes and the gate never decides (it stayed off)
        const int32_t n_main = (int32_t) model.hparams.n_layer_all - (int32_t) model.hparams.n_layer_nextn;
        n_main_layers = n_main;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                if (il >= n_main && il < n_model_layers) {
                    continue;
                }
                il_first = il_first < 0 ? il : std::min(il_first, il);
                il_last  = std::max(il_last, il);
            }
        }

        n_embd = model.hparams.n_embd;
        if (const char * sf = getenv("LLAMA_MOE_STATS_FILE")) {
            stats_f = fopen(sf, "w");
        }
        // the rule is the default in auto mode (DS4 16 GiB: 38.1 vs 33.4 tok/s for the wait-based controller; equal on Qwen);
        // LLAMA_MOE_SHARE_RULE=0 goes back to the waits, =<k> sets the factor
        share_rule = true;
        if (const char * r = getenv("LLAMA_MOE_SHARE_RULE")) {
            share_rule = atof(r) > 0.0;
            rule_k = atof(r) == 1.0 || atof(r) <= 0.0 ? 2.25 : atof(r);
        }
        share_tune = true; // default on (2026-11-26: the rule's best share differs by quant and PC; see tune_step)
        if (const char * st = getenv("LLAMA_MOE_SHARE_TUNE")) {
            share_tune = atoi(st) != 0;
        }
        if (const char * so = getenv("LLAMA_MOE_SHARE_OFF")) { // testing: a fixed offset on the rule, no tuner (A/B of offsets)
            share_off  = std::clamp(atof(so), -0.4, 0.4);
            share_tune = false;
        }
        if (const char * s = getenv("LLAMA_MOE_CPU"); s) {
            hybrid       = true;
            hybrid_auto  = strcmp(s, "auto") == 0;
            hybrid_share = hybrid_auto ? 0.25 : std::clamp(atof(s), 0.0, 1.0);
            // the gate starts with the CPU path off (2026-12-14; LLAMA_MOE_GATE_START=1: on, as before). Starting on, the fetch rule
            // shapes the cache for "on", and a 48-ubatch probe of "off" must upload what that cache never admitted, so "off" kept
            // losing and the CPU path stuck (pcbox1 Qwen3.8 24 GB: W1 191.3 mean, 1 of 4 runs stuck at 185 tok/s 6k/16k decode);
            // starting off: 198.5 (+3.8%), one probe, 0 of 4 stuck. Where the CPU path pays (small caches) a probe of "on" wins
            // by 15% or more and the gate switches
            // ... unless the cache is small next to the experts in RAM (LLAMA_MOE_GATE_START_FRAC, default 0.25; =0 always off):
            // there "on" won every check (Qwen4 3 GB 15%: +4.2%, DS4.1 24 GB 17%: +2.5%, Swift 6 GB 17%: the off start uploaded
            // 60 vs 21 GB) and "off" won only at 50% (Qwen3.8 24 GB: +3.4%). LLAMA_MOE_GATE_START=0/1 forces either
            size_t host_all = 0;
            for (const device & d : devices) {
                host_all += d.host_bytes;
            }
            const double start_frac = getenv("LLAMA_MOE_GATE_START_FRAC") ? atof(getenv("LLAMA_MOE_GATE_START_FRAC")) : 0.25;
            const char * gs_env = getenv("LLAMA_MOE_GATE_START");
            const bool small_cache = gs_env == nullptr && host_all > 0 && (double) size < start_frac*(double) host_all;
            if (hybrid_auto && small_cache) {
                LLAMA_LOG_INFO("%s: hybrid gate: starts with the CPU path on (cache %.0f MiB < %.0f%% of %.0f MiB of host experts; "
                    "LLAMA_MOE_GATE_START_FRAC)\n", __func__, size/1048576.0, 100.0*start_frac, host_all/1048576.0);
                // and with the other experts over half the RAM no probe of "off" either: its uploads read the SSD and push the experts
                // the CPU uses out of the page cache (3060 Ti 8 GB + 16 GB RAM, Windows: 8 probe ubatches, then 10-30 tok/s for four
                // answers instead of 56)
                if ((double) (host_all - size) > 0.5*(double) llama_moe_ram_limit()) {
                    gate_hold = 1 << 30;
                    LLAMA_LOG_INFO("%s: hybrid gate: no probes, the experts outside VRAM exceed half the RAM\n", __func__);
                }
            }
            if (hybrid_auto && !small_cache && !(gs_env && atoi(gs_env) != 0)) {
                gate_on = path_on = false;
                // the first probe early (48 ubatches, not 256; LLAMA_MOE_GATE_FIRST): where the CPU path pays, the off stretch
                // before it uploaded every miss (Qwen4 3 GB 124.1 vs 130.3 starting on, DS4.1 24 GB 25.97 vs 26.63)
                gate_hold = getenv("LLAMA_MOE_GATE_FIRST") ? std::max(8, atoi(getenv("LLAMA_MOE_GATE_FIRST"))) : 48;
            }
            if (const char * lk = getenv("LLAMA_MOE_LATE")) {
                late_k = std::clamp(atoi(lk), 0, 10);
            }
            if (const char * t = getenv("LLAMA_MOE_TAIL_SKIP")) {
                tail_rank = std::max(0, atoi(t));
                if (tail_rank > 0) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_TAIL_SKIP=%d: missed experts that every token routes at rank %d or lower are skipped "
                        "(approximate, not the model's output)\n", __func__, tail_rank, tail_rank);
                }
            }
            pin_cpus = pin_list();
            if (const char * t = getenv("LLAMA_MOE_CPU_THREADS")) {
                n_threads = std::max(1, atoi(t));
            } else if (pin_hybrid) {
                n_threads = (int) pin_cpus.size(); // all P-core hardware threads; the E-cores keep the main thread and the rest
            }
            n_embd = model.hparams.n_embd;
            cpu_backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
            if (!cpu_backend) {
                throw std::runtime_error("MoE cache hybrid mode: failed to create a CPU backend");
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu_backend.get()));
            auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (set_n_threads) {
                set_n_threads(cpu_backend.get(), n_threads);
            }
            LLAMA_LOG_INFO("%s: hybrid mode: %s%.0f%% of the misses are uploaded, the CPU computes the others with %d threads\n", __func__,
                hybrid_auto ? "auto, starting at " : "", 100.0*hybrid_share, n_threads);
            if (const char * k = getenv("LLAMA_MOE_CPU_KERNEL")) {
                use_kernel = strcmp(k, "ggml") != 0;
            }
            guest = use_kernel && getenv("LLAMA_MOE_CPU_GUEST") && atoi(getenv("LLAMA_MOE_CPU_GUEST")) != 0;
            if (const char * p = getenv("LLAMA_MOE_PREFILL_CPU"); p && use_kernel && strcmp(p, "0") != 0) {
                pf       = true;
                pf_fixed = strcmp(p, "auto") == 0 || strcmp(p, "1") == 0 ? -1.0 : std::clamp(atof(p), 0.0, 1.0);
                if (const char * m = getenv("LLAMA_MOE_PREFILL_MAX")) {
                    pf_max = std::max(33, atoi(m));
                }
                if (const char * m = getenv("LLAMA_MOE_PREFILL_MAXT")) {
                    pf_maxt = pf_maxt_used = std::max(1, atoi(m));
                }
                if (const char * m = getenv("LLAMA_MOE_STREAM_USED"); m && !getenv("LLAMA_MOE_PREFILL_MAX")) {
                    pf_max = std::max<int64_t>(pf_max, atoi(m));   // the batches that stage the experts they use (llama_context::stream_used)
                }
                pf_touch = !getenv("LLAMA_MOE_PREFILL_TOUCH") || atoi(getenv("LLAMA_MOE_PREFILL_TOUCH")) != 0;
            }
            if (!pin_cpus.empty()) {
                std::string l;
                for (int i = 0; i < std::min<int>(n_threads, (int) pin_cpus.size()); ++i) l += (i ? "," : "") + std::to_string(pin_cpus[i]);
                LLAMA_LOG_INFO("%s: hybrid mode: CPU threads pinned to %s%s\n", __func__, l.c_str(),
                    pin_hybrid ? " (the P-cores of a hybrid CPU; LLAMA_MOE_CPU_PIN=0 turns this off)" : "");
            }
#ifdef _WIN32
            if (const char * e = getenv("LLAMA_MOE_WIN_ECOQOS"); !e || atoi(e) == 0) {
                // Windows 11 power throttling (EcoQoS) runs a windowless process's threads slowly, parked on a few (E-)cores;
                // ggml exempts its own pool threads, ours start here. Process-wide, so every engine thread is covered
                // (LLAMA_MOE_WIN_ECOQOS=1 keeps Windows' default)
                PROCESS_POWER_THROTTLING_STATE pt = {};
                pt.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
                pt.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
                pt.StateMask   = 0;
                const bool ok = SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &pt, sizeof(pt));
                LLAMA_LOG_INFO("%s: hybrid mode: Windows power throttling off for this process%s\n", __func__, ok ? "" : " (FAILED)");
            }
#endif
            yc_init();
            if (use_kernel) {
                for (int i = 1; i < n_threads; ++i) {
                    helpers.emplace_back([this, i] { helper_loop(i); });
                }
            }
            bool any_q2 = false;
            for (const group & g : groups) {
                for (const ggml_tensor * t : g.ref) any_q2 |= t->type == GGML_TYPE_Q2_0;
            }
            LLAMA_LOG_INFO("%s: hybrid mode: CPU experts by %s%s\n", __func__, use_kernel ? "the MoE cache's kernel" : "ggml graphs",
                use_kernel && q2_dot && any_q2 ? q2_dot_name() : "");
            worker = std::thread([this] { worker_loop(); });
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        // hybrid mode: one more, zero filled, which the experts computed by the CPU read on the device
        // FP4 hot set: n_expert_used more, zero filled, the other pass's pairs of a split layer read them (distinct per token)
        {
            const auto on = [](const char * k) { const char * v = getenv(k); return v && atoi(v) != 0; };
            db_split = hybrid && !has_hot && on("LLAMA_MOE_DOORBELL") && on("LLAMA_MOE_DB_SWAP") && on("LLAMA_MOE_DB_DEVPLAN") && getenv("LLAMA_MOE_DB_SPLIT") ?
                std::clamp(atoi(getenv("LLAMA_MOE_DB_SPLIT")), 0, 32) : 0;
        }
        const int32_t n_extra = (hybrid ? 2 : 1) + (has_hot ? (int32_t) n_expert_used : 0) + db_split;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_extra), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free && dev_budget.count(dev)) {
                d.split = (double) dev_budget.at(dev);
            } else if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // slot lending: one GPU, a VMM-capable device (else the flex bytes stay free for the compute buffers)
        size_t vmm_chunk = 0;
        if (flex_size_req > 0 && devices.size() == 1 && !no_alloc && flex_size_req < size) {
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto fchunk = reg ? (size_t (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_chunk") : nullptr;
            vmm_remap   = reg ? (vmm_remap_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_remap") : nullptr;
            vmm_chunk   = fchunk && vmm_remap ? fchunk(devices[0].buft) : 0;
            if (vmm_chunk > 0) {
                flex_bytes = flex_size_req;
                flex_need  = std::min(flex_need_req, flex_size_req);
                flex_extra = std::min(flex_extra_req, size - flex_size_req);
            } else {
                vmm_remap = nullptr;
                LLAMA_LOG_WARN("%s: slot lending: no VMM on this device; %zu MiB stay free for the prompt batches' compute buffers\n",
                    __func__, flex_size_req >> 20);
                size -= flex_size_req;
            }
        }

        // LLAMA_KV_ONDEMAND=1 (2026-12-19, prototype): the KV cache maps its pages as the conversation grows and the expert cache
        // gives them (vram_give unmaps the tail slots of its pools); the banks need a VMM buffer. One GPU, no slot lending
        // with slot lending too (its VMM buffer already set up): the lent slots are then the top of each pool's active slots,
        // chosen at each release (flex_release); KV grows only outside a lend (prepare() maps a batch's cells before it)
        if (getenv("LLAMA_KV_ONDEMAND") && atoi(getenv("LLAMA_KV_ONDEMAND")) != 0 && vmm_chunk > 0 && devices.size() == 1 && !no_alloc) {
            od_banks = true;
            LLAMA_LOG_INFO("%s: LLAMA_KV_ONDEMAND with slot lending: lent slots follow the pools' active ends\n", __func__);
        } else if (getenv("LLAMA_KV_ONDEMAND") && atoi(getenv("LLAMA_KV_ONDEMAND")) != 0 && vmm_chunk == 0 && devices.size() == 1 && !no_alloc) {
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto fchunk = reg ? (size_t (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_chunk") : nullptr;
            vmm_remap   = reg ? (vmm_remap_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_remap") : nullptr;
            vmm_chunk   = fchunk && vmm_remap ? fchunk(devices[0].buft) : 0;
            od_banks    = vmm_chunk > 0;
            if (!od_banks) {
                vmm_remap = nullptr;
                LLAMA_LOG_WARN("%s: LLAMA_KV_ONDEMAND: no VMM on this device, the expert cache keeps its size\n", __func__);
            }
        }

        // LLAMA_MOE_VRAM_FREQ auto (hybrid, unset): decayed-frequency victims (half-life 256 decode steps) when the host experts not
        // in VRAM exceed half the RAM (the fault_auto rule below): there a miss is often an SSD read, and the 5-13x fewer uploads
        // win. Qwen4-35B Q4_K_M, pcbox 16 GB: 7 GB cache 143 -> 160 tok/s, 3 GB 80.7 -> 98.1; with the experts in RAM (32 / 64 GB)
        // LRU stays (frequency -4..-10%, more misses go to the CPU). LLAMA_MOE_VRAM_FREQ=0 keeps LRU (2026-12-06)
        // not in a no-alloc probe (common_fit_params builds one with the log silenced): the decision is the real context's
        // opt-in since 2026-12-08 (LLAMA_MOE_VRAM_FREQ=auto): as a default it cost 22-25% on pcbox 64 GB (Qwen3.8 IQ3_S 80 -> 60,
        // DS4.1 IQ2_XS 12.8 -> 9.9 tok/s; the rule fired at spill > RAM/2 with the experts still in RAM / page cache)
        const char * fq_env = getenv("LLAMA_MOE_VRAM_FREQ");
        if (hybrid && !no_alloc && fq_env && strcmp(fq_env, "auto") == 0) {
            size_t host = 0;
            for (const device & d : devices) {
                host += d.host_bytes;
            }
            const double spill = host > size ? (double) (host - size) : 0.0;
            const size_t ram   = llama_moe_ram_limit();
            if (ram > 0 && spill > 0.5*ram) {
#ifdef _WIN32
                _putenv_s("LLAMA_MOE_VRAM_FREQ", "0.9972961");   // 0.5^(1/256)
#else
                setenv("LLAMA_MOE_VRAM_FREQ", "0.9972961", 1);
#endif
                LLAMA_LOG_INFO("%s: %.1f GiB of host experts not in VRAM, %.1f GiB of RAM: decayed-frequency cache victims "
                    "(LLAMA_MOE_VRAM_FREQ=0.9972961, half-life 256 steps; =0 keeps LRU)\n", __func__, spill/1073741824.0, ram/1073741824.0);
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
        }
        // every pool holds a verify batch's experts (LLAMA_MOE_POOL_MIN_TOK tokens x n_expert_used, default 4: 3 drafts + 1, =0 off):
        // a call that may route more experts than its pool has slots skips the cache and its layer's experts are copied whole from
        // host memory (2026-12-19, Swift IQ3_XXS 6 GB: the single-layer pools got 27 slots, 4-token verify batches need 32; 6 layers
        // saw 8 decode pairs in the cache, the rest went the large-batch way). The slots come from the largest pools
        {
            const int32_t min_tok = getenv("LLAMA_MOE_POOL_MIN_TOK") ? std::max(0, atoi(getenv("LLAMA_MOE_POOL_MIN_TOK"))) : 4;
            for (size_t id = 0; id < devices.size() && min_tok > 0; ++id) {
                auto floor_of = [&](const group & g) {
                    return std::min<int32_t>((int32_t) g.layers.size()*(int32_t) g.ref[0]->ne[2], min_tok*n_expert_used);
                };
                size_t need = 0;
                int32_t n_up = 0;
                for (group & g : groups) {
                    if (g.id == (int32_t) id && g.n_slots >= n_expert_used && g.n_slots < floor_of(g)) {
                        need += alloc_size(g, floor_of(g)) - alloc_size(g, g.n_slots);
                        n_up++;
                    }
                }
                // take whole slots from the largest pools (by bytes) while they stay above their own floor
                size_t freed = 0;
                while (freed < need) {
                    group * big = nullptr;
                    for (group & g : groups) {
                        if (g.id == (int32_t) id && g.n_slots > floor_of(g) && (big == nullptr || alloc_size(g, g.n_slots) > alloc_size(*big, big->n_slots))) {
                            big = &g;
                        }
                    }
                    if (big == nullptr) {
                        break;
                    }
                    freed += alloc_size(*big, big->n_slots) - alloc_size(*big, big->n_slots - 1);
                    big->n_slots--;
                }
                if (n_up > 0 && freed >= need) {
                    for (group & g : groups) {
                        if (g.id == (int32_t) id && g.n_slots >= n_expert_used && g.n_slots < floor_of(g)) {
                            g.n_slots = floor_of(g);
                        }
                    }
                    LLAMA_LOG_INFO("%s: %d pools raised to %d tokens' experts (%.0f MiB from the largest pools; LLAMA_MOE_POOL_MIN_TOK)\n",
                        __func__, n_up, min_tok, need/1048576.0);
                }
            }
        }
        for (group & g : groups) {
            const int32_t n_expert = g.ref[0]->ne[2];
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                g.lru.slot_map.assign(layers.size(), nullptr);   // read for every layer, e.g. when the RAM's share is filled at start
                continue;
            }
            g.lru.init(layers.size(), n_expert, g.n_slots);
            g.n_act = g.n_slots;
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + g.layers.size() + (late_k > 0 ? g.layers.size()*3 + 1 : 0) + g.layers.size() + 1 + g.layers.size(); // + the GPU-only shadow's slot maps, the late pass, the GPU fetch maps, the hot slots
            n_tensors_host  += g.layers.size()*(hybrid ? 6 : 2) + (late_k > 0 ? g.layers.size()*2 + 1 : 0);
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host + 16); // + the read-back and scratch tensors below (rb_*, pf, ...)
        rb_ids = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, max_batch*64);
        rb_x   = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, max_batch*model.hparams.n_embd);
        rb_w   = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, max_batch*64);
        rb_ids2 = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, max_batch*64);
        rb_w2   = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, max_batch*64);
        fault_pred = getenv("LLAMA_MOE_FAULT_PRED") ? std::clamp(atoi(getenv("LLAMA_MOE_FAULT_PRED")), 0, 16) : 0;
        if (const char * ap = getenv("LLAMA_MOE_ARENA_PRED"); ap && atoi(ap) > 0) {
            fault_pred    = std::clamp(atoi(ap), 1, 16);
            arena_pred_on = true;
        }
#ifdef __linux__
        if (!getenv("LLAMA_MOE_FAULT_THREADS") && hybrid && (!getenv("LLAMA_MOE_FAULT_AUTO") || atoi(getenv("LLAMA_MOE_FAULT_AUTO")) != 0)) {
            // over the RAM the graphs also predict the next layer's experts for the threads (pcbox, Qwen3.8 IQ3_S, 40 GiB of
            // host experts not in VRAM: 32 GB 16.5 -> 23.6 tok/s with 1 predicted expert; 64 GB under 10 faults per second, off)
            size_t host = 0;
            for (const device & d : devices) {
                host += d.host_bytes;
            }
            const double spill = host > size ? (double) (host - size) : 0.0;
            const size_t ram   = llama_moe_ram_limit();
            fault_auto = ram > 0 && spill > 0.5*ram;
            // store mode also when VRAM + RAM may hold every expert but the page cache cannot (all host experts over 85% of
            // the RAM: it would keep copies of the VRAM-cached ones too); fill_complement then places all of them at start
            // (pcbox1 32 GB + RTX 5090, Qwen3.8 IQ3_S: 24 GB not in VRAM of 30.7 GiB RAM was below the spill rule)
            // not when only part fits: pcbox1 128 GB + RTX 5090, DS4.1 IQ2_XS (114.6 GiB not in VRAM, arena 110 GiB) store
            // 30.2 / 30.0 tok/s vs mmap 33.1 / 32.0; experts over the RAM (DS4.1 64 GB, Qwen3.8 32 GB + 16 GB card): store wins
            size_t cma_s = 0, rsv_s = 0;
            const bool fits = (double) host > 0.85*ram && spill <= 0.97*(double) arena_auto_room(cma_s, rsv_s);
            // Qwen4: also where only part fits, if the page cache cannot hold the experts (see llama_moe_mapped_tight)
            const bool tight = model.arch == LLM_ARCH_QWEN4EXP && llama_moe_mapped_tight(model, host);
            store_auto = ram > 0 && (spill > ram || fits || tight) && !getenv("LLAMA_MOE_ARENA_MIB") &&
                (!getenv("LLAMA_MOE_STORE_AUTO") || atoi(getenv("LLAMA_MOE_STORE_AUTO")) != 0);
            if (fault_auto && !getenv("LLAMA_MOE_FAULT_PRED") && !arena_pred_on && spill > ram) {
                fault_pred      = 1;
                fault_pred_auto = true;
            }
            if (fault_auto) {
                LLAMA_LOG_INFO("%s: %.1f GiB of host experts not in VRAM, %.1f GiB of RAM: fault threads switched by the page fault rate%s\n",
                    __func__, spill/1073741824.0, ram/1073741824.0, fault_pred_auto ? ", 1 predicted expert per layer" : "");
            }
        }
        if (const char * c = getenv("LLAMA_MOE_COLD")) {
            cold_on = hybrid && atoi(c) != 0;
        }
        if (cold_on) {
            LLAMA_LOG_INFO("%s: uploaded experts are marked cold in the page cache (LLAMA_MOE_COLD=1)\n", __func__);
        }
#endif
        if ((getenv("LLAMA_MOE_LOOKA") && atoi(getenv("LLAMA_MOE_LOOKA")) > 0) || (getenv("LLAMA_MOE_PREREAD") && atoi(getenv("LLAMA_MOE_PREREAD")) > 0) || fault_pred > 0 ||
                (getenv("LLAMA_MOE_EARLY") && atoi(getenv("LLAMA_MOE_EARLY")) > 0) ||
                (getenv("LLAMA_MOE_FR_PRED") && atoi(getenv("LLAMA_MOE_FR_PRED")) > 0)) {
            rb_la = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, max_batch*64); // la_k <= 64
        }
        if (pf) {
            pf_out = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, pf_max*n_embd);
            pf_x   = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, pf_max*n_embd);
            pf_w   = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, pf_max*n_expert_used);
        }
        ctx_views = init_ctx(2);

        // pinned if the device has a host buffer type: an upload from pageable memory waits for the stream (the expert
        // uploads before it), then the host cannot launch the graph of the split while the experts are uploaded
        ggml_backend_buffer_type_t buft_host = nullptr;
        for (const device & d : devices) {
            if (d.host_bytes > 0 && buft_host == nullptr && getenv("LLAMA_MOE_PAGEABLE") == nullptr) {
                buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            }
        }
        if (buft_host == nullptr) {
            buft_host = ggml_backend_cpu_buffer_type();
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        doorbell = getenv("LLAMA_MOE_DOORBELL") && atoi(getenv("LLAMA_MOE_DOORBELL")) != 0 && buft_host != ggml_backend_cpu_buffer_type() &&
            !no_alloc;
        size_t db_bytes = 0;
        if (doorbell) {
            size_t n_banks = 0;
            for (const group & g : groups) {
                n_banks = std::max(n_banks, g.ref.size());
            }
            db_max_fill = db_max_tok*n_expert_used*(int64_t) n_banks;
            const int64_t n_expert_max = model.hparams.n_expert;
            GGML_UNUSED(n_expert_max);
            db_bytes = GGML_PAD(sizeof(ggml_moe_db), 64) + GGML_PAD(db_max_tok*n_expert_used*sizeof(int32_t), 64) +
                GGML_PAD(db_max_tok*n_embd*sizeof(float), 64) + GGML_PAD(db_max_tok*n_expert_used*sizeof(float), 64) +
                GGML_PAD(db_max_tok*n_expert_used*sizeof(int32_t), 64) + 8 + GGML_PAD(db_max_fill*sizeof(ggml_moe_db_fill), 64);
            if (late_k > 0) {
                // the late section: n_late, pad, the late uploads, late slots and ranks [8*K] each
                db_bytes += 8 + db_max_fill*sizeof(ggml_moe_db_fill) + 2*db_max_tok*late_k*sizeof(int32_t);
            }
            db_bytes += GGML_PAD((2 + db_max_tok*64)*sizeof(int32_t), 64);   // the predicted ids (pre-read): k, n, ids (k <= 64)
        }

        shadow_gpu_mode = getenv("LLAMA_MOE_SHADOW") && atoi(getenv("LLAMA_MOE_SHADOW")) == 2;
        fetch_mode = getenv("LLAMA_MOE_GPU_FETCH") && atoi(getenv("LLAMA_MOE_GPU_FETCH")) != 0 && devices.size() == 1 && !shadow_gpu_mode;
        if (fetch_mode) {
            if (const char * s = getenv("LLAMA_MOE_FETCH_SHARE")) {
                fetch_share = std::clamp(atof(s), 0.0, 1.0);
            }
            int32_t n_cached = 0, n_exp = 0;
            for (const group & g : groups) {
                if (g.n_slots > 0) {
                    n_cached += (int32_t) g.layers.size();
                    n_exp = std::max<int32_t>(n_exp, (int32_t) g.ref[0]->ne[2]);
                }
            }
            if (n_cached > 0) {
                fmap_all = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I32, n_exp, n_cached);
                ggml_format_name(fmap_all, "moe_cache.fmap");
            } else {
                fetch_mode = false;
            }
        }
        int32_t fmap_row = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            ggml_context * bctx = ctx;  // slot lending: the banks and their views in their own context (a VMM buffer)
            if (flex_bytes > 0 || od_banks) {
                if (!bank_ctx) {
                    size_t nb = 0;
                    for (const group & gg : groups) {
                        nb += gg.ref.size()*(1 + gg.layers.size());
                    }
                    ggml_init_params bp = { nb*ggml_tensor_overhead() + 1024, nullptr, true };
                    bank_ctx.reset(ggml_init(bp));
                }
                bctx = bank_ctx.get();
            }
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(bctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_extra);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_experts_of(model, il);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    // hybrid mode: the zero slot (index n_slots) is part of the view
                    ggml_tensor * cached = ggml_view_3d(bctx, bank, bank->ne[0], bank->ne[1], g.n_slots + (hybrid ? 1 : 0) + (has_hot ? (int32_t) n_expert_used : 0) + db_split, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                if (fetch_mode && g.id == 0) {
                    l.fmap_dev = ggml_view_2d(ctx, fmap_all, 1, g.ref[0]->ne[2], sizeof(int32_t), (size_t) fmap_row*fmap_all->nb[1]);
                    ggml_format_name(l.fmap_dev, "moe_cache.fmap-%d", il);
                    l.fmap_row = fmap_row++;
                }
                if (shadow_gpu_mode && hybrid) {
                    l.smap_dev = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.smap_dev, "moe_cache.smap_dev-%d", il);
                }
                if (has_hot && hybrid && il >= n_model_layers) {
                    // single-split layers (hot_slots): the hot pass's slots, written by the cold lookup
                    l.hm_dev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_expert_used);
                    ggml_format_name(l.hm_dev, "moe_cache.hot_slots-%d", il);
                }
                layer_of[l.slot_map] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (doorbell) {
                    l.db = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, db_bytes/sizeof(int32_t));
                    ggml_format_name(l.db, "moe_cache.db-%d", il);
                    db_layers.push_back(il);
                }
                if (hybrid) {
                    // FP4 hot set: cache layer n_model_layers + i holds model layer i's hot tensors (no biases)
                    const bool hot_l = il >= n_model_layers;
                    const llama_layer & ml = model.layers[hot_l ? il - n_model_layers : il];
                    l.up      = hot_l ? ml.ffn_up_exps_hot   : ml.ffn_up_exps;
                    l.gate    = hot_l ? ml.ffn_gate_exps_hot : ml.ffn_gate_exps;
                    l.down    = hot_l ? ml.ffn_down_exps_hot : ml.ffn_down_exps;
                    l.gate_up = hot_l ? nullptr : ml.ffn_gate_up_exps;
                    l.b_up      = hot_l ? nullptr : ml.ffn_up_exps_b;
                    l.b_gate    = hot_l ? nullptr : ml.ffn_gate_exps_b;
                    l.b_down    = hot_l ? nullptr : ml.ffn_down_exps_b;
                    l.b_gate_up = hot_l ? nullptr : ml.ffn_gate_up_exps_b;
                    for (const ggml_tensor * b : { l.b_up, l.b_gate, l.b_down, l.b_gate_up }) {
                        l.bias_ok = l.bias_ok && (b == nullptr || (b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                            b->buffer && ggml_backend_buffer_is_host(b->buffer)));
                    }
                    if (!l.bias_ok) {
                        LLAMA_LOG_WARN("%s: hybrid mode: layer %d's expert biases are not F32 in host memory; its missed experts are all uploaded\n",
                            __func__, il);
                    }
                    l.cpu_out = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_F32, n_embd, max_batch);
                    ggml_format_name(l.cpu_out, "moe_cache.cpu_out-%d", il);
                    layer_of_out[l.cpu_out] = il;
                    l.map_dev.resize(g.ref[0]->ne[2]);
                    l.map_pin = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, g.ref[0]->ne[2]);
                    ggml_format_name(l.map_pin, "moe_cache.map_pin-%d", il);
                    l.flag = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 4);
                    ggml_format_name(l.flag, "moe_cache.flag-%d", il);
                    l.pf_flag = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 4 + (pf ? pf_max : 0));
                    ggml_format_name(l.pf_flag, "moe_cache.pf_flag-%d", il);
                    if (late_k > 0) {
                        ggml_context * dc = devices[g.id].ctx.get();
                        l.l_slots     = ggml_new_tensor_1d(dc, GGML_TYPE_I32, late_k*8);
                        l.l_w         = ggml_new_tensor_1d(dc, GGML_TYPE_F32, late_k*8);
                        l.l_flag      = ggml_new_tensor_1d(dc, GGML_TYPE_I32, 4);
                        l.l_slots_pin = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, late_k*8);
                        l.l_w_pin     = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, late_k*8);
                    }
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }
        if (late_k > 0 && hybrid) {
            lt_zero.assign(devices.size(), nullptr);
            for (size_t id = 0; id < devices.size(); ++id) {
                if (devices[id].ctx) {
                    lt_zero[id] = ggml_new_tensor_1d(devices[id].ctx.get(), GGML_TYPE_F32, n_embd*8);
                }
            }
            lt_ring = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 256);
        }

        if (no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.buf.get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                // with slot lending the banks live in their own buffer: this context may then hold nothing to allocate
                bool any = false;
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr && !any; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    any = t->data == nullptr && t->view_src == nullptr;
                }
                if (!any) {
                    continue;
                }
                d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
                if (!d.buf) {
                    throw std::runtime_error("failed to allocate the MoE cache buffers");
                }
                ggml_backend_buffer_clear(d.buf.get(), 0);
                // with slot lending the size stays the banks' (this buffer then holds only small tensors: the hot slots)
                if (!bank_ctx) {
                    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                }
            }
            if (bank_ctx) {
                lend_alloc(vmm_chunk);
            }
            if (od_banks) {
                for (group & g : groups) {
                    g.od_end.clear();
                    for (const ggml_tensor * b : g.banks) {
                        g.od_end.push_back((size_t) g.n_slots*b->nb[2]/vmm_chunk*vmm_chunk);   // the zero slots' chunk and after stay
                    }
                }
            }
            // the slots past n_slots (hybrid zero slot, FP4 hot set zero slots, MMQ padding) must decode to zero; zero bytes do
            // for the ggml types (zero scale), not for VQ2 (code 0 is a codebook entry, T = 0 is scale 1): its blocks get
            // T = -128 (scale <= 2^-64: values below 1e-18; 0 in the f16 tiles of the prompt kernel)
            for (const group & g : groups) {
                for (ggml_tensor * bank : g.banks) {
                    if (bank->type != GGML_TYPE_VQ2 || bank->ne[2] <= g.n_slots) {
                        continue;
                    }
                    const size_t es = bank->nb[2], nb = es/sizeof(block_vq2);
                    std::vector<block_vq2> z(nb);
                    for (block_vq2 & b : z) {
                        memset(&b, 0, sizeof(b));
                        b.T = -128;
                    }
                    for (int64_t sl = g.n_slots; sl < bank->ne[2]; ++sl) {
                        ggml_backend_tensor_set(bank, z.data(), (size_t) sl*es, es);
                    }
                }
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());
            LLAMA_LOG_INFO("%s: slot maps in %s\n", __func__, ggml_backend_buft_name(buft_host));

            // flag mode: the device reads cpu_out and the flags from pinned memory
            flag_mode = hybrid && buft_host != ggml_backend_cpu_buffer_type() && getenv("LLAMA_MOE_CPU_COPY") == nullptr;
            for (layer & l : layers) {
                if (l.flag != nullptr) {
                    memset(l.flag->data, 0, ggml_nbytes(l.flag));
                    memset(l.pf_flag->data, 0, ggml_nbytes(l.pf_flag));
                }
            }
            pf = pf && flag_mode;
            pf_gi.assign(layers.size(), nullptr);
            for (size_t il = 0; il < std::min(layers.size(), model.layers.size()); ++il) {
                const llama_layer & ml = model.layers[il];
                if (layers[il].ig >= 0 && ml.ffn_gate_inp != nullptr && ml.ffn_gate_tid2eid == nullptr && ml.ffn_exp_probs_b == nullptr &&
                        ml.ffn_gate_inp->ne[0] == n_embd) {
                    pf_gi[il] = ml.ffn_gate_inp;
                }
            }
            if (pf) {
                LLAMA_LOG_INFO("%s: hybrid prefill share: ubatches of 33 to %d tokens, the CPU computes %s of the missed experts used by at most %d tokens\n",
                    __func__, (int) pf_max, pf_fixed < 0.0 ? "a measured share" : (std::to_string(pf_fixed).substr(0, 4) + " of the uploads").c_str(), pf_maxt);
            }
            doorbell = doorbell && (!hybrid || flag_mode);
            if (late_k > 0) {
                // the late pass needs the hybrid layer state (expert input, router weights) and every miss uploaded
                const bool ok = hybrid && flag_mode && !up_order && lt_ring != nullptr && devices.size() == 1;
                if (ok) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                    lt_backend = ggml_backend_dev_init(dev, nullptr);
                }
                if (!ok || !lt_backend) {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_LATE needs the hybrid flag mode (LLAMA_MOE_CPU) on one device without upload order: off\n", __func__);
                    late_k = 0;
                } else {
                    LLAMA_LOG_INFO("%s: late pass: the missed experts are uploaded on a second stream while the cached ones are computed, then a pass of %d slots per token\n", __func__, late_k);
                }
            }
            if (doorbell) {
                for (int32_t il : db_layers) {
                    layer & l = layers[il];
                    memset(l.db->data, 0, ggml_nbytes(l.db));
                    ggml_moe_db * h = (ggml_moe_db *) l.db->data;
                    size_t off = GGML_PAD(sizeof(ggml_moe_db), 64);
                    h->ids_off  = off; off += GGML_PAD(db_max_tok*n_expert_used*sizeof(int32_t), 64);
                    h->x_off    = off; off += GGML_PAD(db_max_tok*n_embd*sizeof(float), 64);
                    h->w_off    = off; off += GGML_PAD(db_max_tok*n_expert_used*sizeof(float), 64);
                    db_pred_off = off;   // pad[1] is set to it when the pre-read is on
                    off += GGML_PAD((2 + db_max_tok*64)*sizeof(int32_t), 64);
                    h->ans_off   = off;
                    h->slots_cap = GGML_PAD(db_max_tok*n_expert_used, 2);
                    h->max_fill  = db_max_fill;
                    h->pad[0]    = late_k;
                    GGML_ASSERT(off + h->slots_cap*sizeof(int32_t) + 8 + db_max_fill*sizeof(ggml_moe_db_fill) +
                        (late_k > 0 ? 8 + db_max_fill*sizeof(ggml_moe_db_fill) + 2*db_max_tok*late_k*sizeof(int32_t) : 0) <= ggml_nbytes(l.db));
                }
                if (getenv("LLAMA_MOE_DB_CE") && atoi(getenv("LLAMA_MOE_DB_CE")) != 0) {
                    ce_backend = ggml_backend_dev_init(ggml_backend_get_device(devices[0].backend), nullptr);
                    LLAMA_LOG_INFO("%s: doorbell uploads by the copy engine (LLAMA_MOE_DB_CE)%s\n", __func__, ce_backend ? "" : ": no second backend, off");
                }
                db_thread = std::thread([this] { db_loop(); });
                LLAMA_LOG_INFO("%s: doorbell mode: ubatches of up to %d tokens look up their experts without a split per layer\n", __func__, (int) db_max_tok);
                const char * dsw = getenv("LLAMA_MOE_DB_SWAP");
                if (const char * da = getenv("LLAMA_MOE_DB_ASYNC"); ((da && atoi(da) > 0) || (dsw && atoi(dsw) > 0)) && hybrid && flag_mode) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                    as_backend = ggml_backend_dev_init(dev, nullptr);
                    if (as_backend && dsw && atoi(dsw) > 0) {
                        db_swap = atoi(dsw);
                        // the swap tier sends the misses to the CPU and skips the gate (gate_step): since the gate starts with the CPU
                        // path off (2026-12-14) it stayed off here, every miss was uploaded inline by k_moe_db_upload and the device
                        // plan never ran (x = null). The tier needs the CPU path on
                        gate_on = true;
                        path_on = true;
                        if (const char * dd = getenv("LLAMA_MOE_DB_SWAP_DECAY")) { sw_decay = (float) atof(dd); sw_decay_auto = false; }
                        sw_cnt.resize(groups.size());
                        sw_used.resize(groups.size());
                        sw_spend.resize(groups.size());
                        as_pend.resize(groups.size());
                        for (size_t ig = 0; ig < groups.size(); ++ig) {
                            sw_cnt[ig].assign((size_t) groups[ig].lru.n_expert*layers.size(), 0.0f);
                            sw_used[ig].assign((size_t) groups[ig].n_slots, -1);
                            sw_spend[ig].assign((size_t) groups[ig].n_slots, 0);
                            as_pend[ig].assign((size_t) groups[ig].lru.n_expert*layers.size(), 0);
                        }
                        as_thread = std::thread([this] { as_loop(); });
                        LLAMA_LOG_INFO("%s: doorbell swap tier: the misses go to the CPU; up to %d swaps a window by routing counts (decay %.2f) on a second stream\n", __func__, db_swap, sw_decay);
                        if (getenv("LLAMA_MOE_DB_DEVPLAN") && atoi(getenv("LLAMA_MOE_DB_DEVPLAN")) != 0) {
                            db_devplan = true;
                            for (int32_t il : db_layers) {
                                ggml_moe_db * h = (ggml_moe_db *) layers[il].db->data;
                                h->dp_map  = (uint64_t) (uintptr_t) layers[il].slot_map->data;
                                h->dp_zero = (uint32_t) groups[layers[il].ig].n_slots;
                                h->dp_on   = 1;
                                const group & g = groups[layers[il].ig];
                                if (db_split > 0 && layers[il].experts.size() <= 4) {
                                    h->sp_first = (uint32_t) g.n_slots + 1;
                                    h->sp_nb    = (uint32_t) layers[il].experts.size();
                                    h->sp_share = 0.0f;
                                    for (uint32_t ip = 0; ip < h->sp_nb; ++ip) {
                                        h->sp_src[ip] = (uint64_t) (uintptr_t) layers[il].experts[ip]->data;
                                        h->sp_dst[ip] = (uint64_t) (uintptr_t) g.banks[ip]->data;
                                        h->sp_esz[ip] = layers[il].experts[ip]->nb[2];
                                    }
                                    h->sp_n = (uint32_t) db_split;
                                }
                            }
                            LLAMA_LOG_INFO("%s: doorbell device plan: the device looks up its slots, the host only gets the misses (LLAMA_MOE_DB_DEVPLAN)\n", __func__);
                        }
                    } else if (as_backend) {
                        db_async = atoi(da);
                        as_pend.resize(groups.size());
                        for (size_t ig = 0; ig < groups.size(); ++ig) {
                            as_pend[ig].assign((size_t) groups[ig].lru.n_expert*layers.size(), 0);
                        }
                        as_thread = std::thread([this] { as_loop(); });
                        LLAMA_LOG_INFO("%s: doorbell background admission: the misses go to the CPU, up to %d of each layer's are copied in on a second stream\n", __func__, db_async);
                    } else {
                        LLAMA_LOG_WARN("%s: doorbell background admission: no second backend for the device, off\n", __func__);
                    }
                }
            }
            if (hybrid) {
                LLAMA_LOG_INFO("%s: hybrid: the CPU's output is %s\n", __func__, flag_mode ? "read by the GPU after a flag (flag mode)" : "copied as a host weight");
            }
#if defined(__linux__) || defined(_WIN32)
            willneed = getenv("LLAMA_MOE_WILLNEED") ? atoi(getenv("LLAMA_MOE_WILLNEED")) > 0 : willneed_default();
            if (willneed) {
                LLAMA_LOG_INFO("%s: missed experts are prefetched (MADV_WILLNEED / PrefetchVirtualMemory) right after each layer's plan (LLAMA_MOE_WILLNEED=0: off)\n", __func__);
            }
#endif

                if (fault_auto && (!flag_mode || doorbell)) {
                    fault_auto = false;
                    if (fault_pred_auto) {
                        fault_pred      = 0;
                        fault_pred_auto = false;
                    }
                }
                const char * a = getenv("LLAMA_MOE_LOOKA");
                const bool ea_env = (getenv("LLAMA_MOE_EARLY") && atoi(getenv("LLAMA_MOE_EARLY")) > 0) ||
                                    (getenv("LLAMA_MOE_FR_PRED") && atoi(getenv("LLAMA_MOE_FR_PRED")) > 0);
                preread =getenv("LLAMA_MOE_PREREAD") && atoi(getenv("LLAMA_MOE_PREREAD")) > 0 && use_kernel;
                if ((((a && atoi(a) > 0) || preread || fault_pred > 0 || ea_env) && hybrid && devices.size() == 1 && !doorbell && rb_la) ||
                        (preread && hybrid && devices.size() == 1 && doorbell)) {
                la_budget = a && !doorbell ? std::max(0, atoi(a)) : 0;
                la_k = la_budget > 0 || (ea_env && !preread) ? 8 : doorbell ? 4 : 12;
                if (const char * k = getenv("LLAMA_MOE_LOOKA_K")) {
                    la_k = std::clamp(atoi(k), 1, 64);
                }
                la_pred_on = true;
                la_gating = model.hparams.expert_gating_func;
                la_gi.assign(layers.size(), nullptr);
                la_bi.assign(layers.size(), nullptr);
                size_t n_pred = 0;
                for (size_t il = 0; il < (size_t) n_model_layers; ++il) {
                    const llama_layer & ml = model.layers[il];
                    if (layers[il].ig < 0 || ml.ffn_gate_inp == nullptr || ml.ffn_gate_tid2eid != nullptr || ml.ffn_gate_inp->ne[0] != n_embd) {
                        continue;
                    }
                    la_gi[il] = ml.ffn_gate_inp;
                    la_bi[il] = ml.ffn_exp_probs_b;
                    n_pred++;
                }
                if (preread && doorbell) {
                    // doorbell: the device writes the predictions into each layer's block with its ids
                    if (const char * t = getenv("LLAMA_MOE_PREREAD_TOP")) pr_top = std::clamp(atoi(t), 1, 64);
                    if (const char * t = getenv("LLAMA_MOE_PREREAD_MAX")) pr_cap = std::clamp(atoi(t), 1, 64);
                    la_k = std::max(la_k, pr_top);
                    for (int32_t il : db_layers) {
                        ((ggml_moe_db *) layers[il].db->data)->pad[1] = db_pred_off;
                    }
                    pr_pred_of.assign(layers.size(), {});
                    pr_chunk = 16384;
                    if (const char * t = getenv("LLAMA_MOE_PREREAD_CHUNK")) pr_chunk = std::max<size_t>(4096, (size_t) atoll(t) & ~(size_t) 63);
                }
                if (preread) {
                    LLAMA_LOG_INFO("%s: pre-read: the CPU pool reads each token's top %d predicted, uncached experts of the next layer between jobs (%zu layers%s)\n",
                        __func__, doorbell ? pr_top : la_k, n_pred, (doorbell ? ", doorbell, at most " + std::to_string(pr_cap) + " experts per layer" : std::string()).c_str());
                }
                if (la_budget > 0) {
                la_mark.resize(groups.size());
                la_pend.resize(groups.size());
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    la_mark[ig].assign(groups[ig].n_slots, 0);
                    la_pend[ig].assign(groups[ig].n_slots, 0);
                }
                la_lazy = !getenv("LLAMA_MOE_LOOKA_LAZY") || atoi(getenv("LLAMA_MOE_LOOKA_LAZY")) != 0;
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                la_backend = ggml_backend_dev_init(dev, nullptr);
                la_event   = la_backend ? ggml_backend_event_new(dev) : nullptr;
                if (!la_backend || !la_event) {
                    LLAMA_LOG_WARN("%s: lookahead: no second backend or event for the device, off\n", __func__);
                    if (la_backend) { ggml_backend_free(la_backend); la_backend = nullptr; }
                } else {
                    la_thread = std::thread([this] { la_loop(); });
                    la_all = getenv("LLAMA_MOE_LOOKA_ALL") && atoi(getenv("LLAMA_MOE_LOOKA_ALL")) != 0;
                    LLAMA_LOG_INFO("%s: lookahead prefetch: up to %d experts per layer from each token's top %d, %zu layers predicted\n",
                        __func__, la_budget, la_k, n_pred);
                }
                }
            }
            fq_pred = getenv("LLAMA_MOE_FR_PRED") ? std::max(0, atoi(getenv("LLAMA_MOE_FR_PRED"))) : 0;
            fq_idle = getenv("LLAMA_MOE_FR_IDLE") ? std::max(0, atoi(getenv("LLAMA_MOE_FR_IDLE"))) : 0;
            fq_pprob  = getenv("LLAMA_MOE_FR_PPROB") && atoi(getenv("LLAMA_MOE_FR_PPROB")) != 0;
            fq_pbonus = getenv("LLAMA_MOE_FR_PBONUS") ? (float) atof(getenv("LLAMA_MOE_FR_PBONUS")) : (fq_pprob ? 1.0f : 0.0f);
            if ((fq_pred > 0 || fq_idle > 0) && hybrid && devices.size() == 1 && !doorbell && !groups.empty() && groups[0].lru.fr_on) {
                if (fq_pred > 0 && !la_pred_on) fq_pred = 0;
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                fq_backend = ggml_backend_dev_init(dev, nullptr);
                fq_up_ev   = fq_backend ? ggml_backend_event_new(dev) : nullptr;
                fq_ev      = fq_backend ? ggml_backend_event_new(dev) : nullptr;
                if (fq_backend && fq_up_ev && fq_ev && (fq_pred > 0 || fq_idle > 0)) {
                    fq_on = true;
                    fq_mark.resize(groups.size());
                    for (size_t ig = 0; ig < groups.size(); ++ig) fq_mark[ig].assign(groups[ig].n_slots, 0);
                    LLAMA_LOG_INFO("%s: fetch rule idle-time copies: up to %d predicted next-layer experts (usage bonus %.2f%s) and %d CPU-computed experts per layer, copied after the layer's CPU job\n",
                        __func__, fq_pred, fq_pbonus, fq_pprob ? " x share of tokens predicting" : "", fq_idle);
                } else {
                    LLAMA_LOG_WARN("%s: fetch rule idle-time copies: no second backend or events, off\n", __func__);
                }
            }
            if (!fq_on && getenv("LLAMA_MOE_EARLY") && atoi(getenv("LLAMA_MOE_EARLY")) > 0 && la_pred_on && la_budget == 0 && hybrid && devices.size() == 1 && !doorbell) {
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
                ea_backend = ggml_backend_dev_init(dev, nullptr);
                ea_up_ev   = ea_backend ? ggml_backend_event_new(dev) : nullptr;
                ea_ev      = ea_backend ? ggml_backend_event_new(dev) : nullptr;
                if (ea_backend && ea_up_ev && ea_ev) {
                    ea_on = true;
                    ea_spare.assign(groups.size(), -1);
                    LLAMA_LOG_INFO("%s: LLAMA_MOE_EARLY: the next layer's most predicted uncached expert (each token's top %d) is copied into a spare slot when a layer's CPU job ends\n", __func__, la_k);
                } else {
                    LLAMA_LOG_WARN("%s: LLAMA_MOE_EARLY: no second backend or events for the device, off\n", __func__);
                }
            }
            const char * am = getenv("LLAMA_MOE_ARENA_MIB") ? getenv("LLAMA_MOE_ARENA_MIB") : store_auto ? "auto" : nullptr;
            const char * ft = getenv("LLAMA_MOE_FAULT_THREADS");
            // LLAMA_MOE_ARENA_MIB=auto: store mode, the arena is the experts' RAM copy (see moe_arena::drop_page_cache)
            const bool am_auto = am && strcmp(am, "auto") == 0;
            const bool am_on   = am && (atoll(am) > 0 || am_auto);
            if (store_auto && am_on && hybrid && flag_mode && !doorbell && !la_backend) {
                LLAMA_LOG_INFO("%s: store mode: the experts do not fit in the page cache beside the VRAM cache; the arena holds their RAM copy (LLAMA_MOE_STORE_AUTO=0: off)\n", __func__);
            }
            fault_auto = fault_auto && !am_on && !la_backend;
            const int n_ft = ft ? atoi(ft) : fault_auto ? 16 : 0;
            if ((am_on || n_ft > 0) && hybrid && flag_mode && !doorbell && !la_backend) {
                const bool touch = !am_on;
                std::vector<std::vector<ggml_tensor *>> ex(layers.size());
                int32_t n_exp = 0;
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (layers[il].ig >= 0) {
                        // an MTP layer requantized at load (LLAMA_MTP_EXPERT_TYPE) has its own pinned copy and no file behind it: it stays
                        // out of the arena, reads fall back to that copy (it used to turn the arena off: 6 GB card + 16 GB RAM 63 -> 25 tok/s)
                        const ggml_tensor * w0 = layers[il].experts.empty() ? nullptr : layers[il].experts[0];
                        if (!touch && (int32_t) il >= n_main_layers && (int32_t) il < n_model_layers && w0 && w0->buffer &&
                                strcmp(ggml_backend_buffer_name(w0->buffer), "CPU_Mapped") != 0) {
                            continue;
                        }
                        ex[il]  = layers[il].experts;
                        n_exp   = std::max(n_exp, (int32_t) layers[il].slot_map->ne[1]);   // FP4 hot set: the hot layers have fewer
                    }
                }
                arena = std::make_unique<moe_arena>();
                arena->touch_only = touch;
                arena->no_wait    = touch && (fault_auto || (getenv("LLAMA_MOE_FAULT_NOWAIT") && atoi(getenv("LLAMA_MOE_FAULT_NOWAIT")) != 0));
                arena->chunk_size = touch ? 128 << 10 : 1 << 20;
                if (const char * c = getenv("LLAMA_MOE_ARENA_CHUNK_KIB")) {
                    arena->chunk_size = std::max<size_t>(4, (size_t) atoll(c)) << 10;
                }
                const int n_rd = touch ? n_ft : getenv("LLAMA_MOE_ARENA_THREADS") ? std::max(0, atoi(getenv("LLAMA_MOE_ARENA_THREADS"))) : am_auto ? 8 : 4;
                if (touch && arena->init(ex, n_exp)) {
                    arena->start(nullptr, 0, n_rd);
                    LLAMA_LOG_INFO("%s: fault threads: %d threads%s touch each layer's missed experts in %zu KiB pieces%s\n",
                        __func__, n_rd, arena->no_wait ? " (no wait)" : " and the caller", arena->chunk_size >> 10,
                        fault_auto ? ", while there are many page faults" : "");
                } else if (!touch && arena->init(ex, n_exp)) {
                    size_t size = (size_t) std::max(0LL, atoll(am)) << 20;
                    if (am_auto) {
                        // the RAM the kernel could give after dropping the experts' pages, less a reserve (the server's prompt
                        // cache, host compute buffers, the OS); never more than all the experts
                        const size_t n_drop = arena->drop_page_cache();
                        size_t cma = 0, rsv = 0;
                        const size_t room = arena_auto_room(cma, rsv);
                        const size_t all = arena->all_bytes();
                        size = std::min(all, room);
                        // one copy per expert (store mode, exclusive): the experts the VRAM cache holds need no RAM slot, so
                        // the arena needs all - VRAM + slack for the copy-backs; the rest stays page cache (Qwen4 n-gram table:
                        // pcbox 16 GB card + 16 GB RAM, 12 GiB pinned for 9.5 needed, 16k prompt 22.6 -> 11.6 s mean, W1 260 -> 266
                        // , 2026-12-14). LLAMA_MOE_ARENA_TRIM=0: off; =N: N MiB of slack (default 512; 1024: 16k 14.9 s, 512: 11.6 s, W1 equal).
                        const bool excl_next = am_auto && (!getenv("LLAMA_MOE_ARENA_EXCL") || atoi(getenv("LLAMA_MOE_ARENA_EXCL")) != 0);
                        const char * trim_env = getenv("LLAMA_MOE_ARENA_TRIM");
                        const long long trim_mib = trim_env ? atoll(trim_env) : 512;
                        if (excl_next && trim_mib > 0) {
                            size_t vram = 0;
                            for (const group & g : groups) {
                                if (g.n_slots <= 0 || g.layers.empty()) continue;
                                const size_t per = g.host_bytes / ((size_t) g.layers.size() * (size_t) g.ref[0]->ne[2]);
                                vram += (size_t) g.n_slots * per;
                            }
                            const size_t need = (all > vram ? all - vram : 0) + ((size_t) trim_mib << 20);
                            if (vram > 0 && need < size) {
                                LLAMA_LOG_INFO("%s: arena trim: %.1f GiB instead of %.1f (all experts %.1f - VRAM cache %.1f + slack %.1f GiB); %.1f GiB left to the page cache (LLAMA_MOE_ARENA_TRIM=0: off)\n",
                                    __func__, need/1073741824.0, size/1073741824.0, all/1073741824.0, vram/1073741824.0, trim_mib/1024.0, (size - need)/1073741824.0);
                                size = need;
                            }
                        }
                        LLAMA_LOG_INFO("%s: arena auto: %.1f GiB of expert pages dropped from the page cache, %.1f GiB available (CMA %.1f GiB not counted), reserve %.1f GiB, all experts %.1f GiB\n",
                            __func__, n_drop/1073741824.0, (room + rsv)/1073741824.0, cma/1073741824.0, rsv/1073741824.0, all/1073741824.0);
                    }
                    const int64_t t0 = ggml_time_us();
                    arena_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, size + moe_arena::align));
                    if (arena_buf) {
                        uint8_t * mem = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(arena_buf.get()), moe_arena::align);
                        arena->start(mem, size, n_rd);
                        arena_store = am_auto;
                        arena->async_reads = am_auto && (!getenv("LLAMA_MOE_ARENA_ASYNC") || atoi(getenv("LLAMA_MOE_ARENA_ASYNC")) != 0);
                        arena_excl = am_auto && (!getenv("LLAMA_MOE_ARENA_EXCL") || atoi(getenv("LLAMA_MOE_ARENA_EXCL")) != 0);
                        // store mode keeps LRU unless LLAMA_MOE_VRAM_RULE=fetch is set: the early copy-back takes the next victims
                        // from the LRU list, and the fetch rule evicts others (pcbox 64 GB DS4.1 IQ2_XS, 2026-12-13: early copy-backs
                        // 233k -> 40k, 385 -> 1478 GiB copied back, CPU job 987 -> 1489 us, -7% tok/s)
                        if (arena_excl && !(getenv("LLAMA_MOE_VRAM_RULE") && strcmp(getenv("LLAMA_MOE_VRAM_RULE"), "fetch") == 0)) {
                            bool any = false;
                            for (auto & gr : groups) {
                                any = any || gr.lru.fr_on;
                                gr.lru.fr_on = false;
                            }
                            if (any) {
                                LLAMA_LOG_INFO("%s: store mode: the VRAM cache keeps the LRU rule (LLAMA_MOE_VRAM_RULE=fetch: the fetch rule)\n", __func__);
                            }
                            if (fq_on) {
                                fq_on = false;
                                LLAMA_LOG_INFO("%s: store mode: fetch rule idle-time copies off (they need the fetch rule)\n", __func__);
                            }
                        }
                        if (arena_excl && devices.size() == 1 && getenv("LLAMA_MOE_ARENA_EARLY") && atoi(getenv("LLAMA_MOE_ARENA_EARLY")) != 0) {
                            wb_backend = ggml_backend_dev_init(ggml_backend_get_device(devices[0].backend), nullptr);
                            if (wb_backend && getenv("LLAMA_MOE_ARENA_EARLY_EV") && atoi(getenv("LLAMA_MOE_ARENA_EARLY_EV")) != 0) {
                                ggml_backend_dev_t dv = ggml_backend_get_device(devices[0].backend);
                                wb_ev = ggml_backend_event_new(dv);
                                wbup_ev = ggml_backend_event_new(dv);
                                wb_ev_mode = wb_ev != nullptr && wbup_ev != nullptr;
                            }
                        }
                        LLAMA_LOG_INFO("%s: arena: %d experts in %zu pools (slots of up to %.2f MiB) in %zu MiB of %s (%.1f s), O_DIRECT reads of %zu KiB by %d readers and the caller\n",
                            __func__, arena->n_slots, arena->pool_size.size(), arena->slot_size/1048576.0, size >> 20, ggml_backend_buft_name(buft_host),
                            (ggml_time_us() - t0)/1e6, arena->chunk_size >> 10, n_rd);
                    } else {
                        LLAMA_LOG_WARN("%s: arena: cannot allocate %zu MiB, no arena\n", __func__, size >> 20);
                        arena.reset();
                    }
                } else {
                    arena.reset();
                }
            }
        if (hybrid && share_rule) {
                probe_link();
                if (share_tune && hybrid_auto) {
                    tune_setup(model);
                }
            }
            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.lru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                }
            }
        }

        if (fetch_mode && !no_alloc) {
            fetch_init();
        }
        if (hybrid && !fetch_mode && !no_alloc && getenv("LLAMA_MOE_INPLACE") && atoi(getenv("LLAMA_MOE_INPLACE")) > 0) {
            inplace_init();
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        if (bank_buf) {
            ggml_backend_buffer_set_usage(bank_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                }
            }
        }

        // adaptive draft count (2026-12-06): a verify step is a small batch whose experts get more diverse with every draft
        // token, so where the cache holds a small share of each layer's experts, one draft less (the server subtracts
        // LLAMA_MOE_DRAFT_CUT from each round's count, keeping at least 1). Qwen4-35B 3.22 GiB (15.7%): 2 drafts 123.0 vs 3
        // 113.6, 7.5 GiB (37%) 192.7 vs 180.0, 10 GiB (48%) 217.5 vs 213.2. LLAMA_MOE_DRAFT_COV sets the threshold (default 0.50); a user-set LLAMA_MOE_DRAFT_CUT wins
        // opt-in since 2026-12-08 (LLAMA_MOE_DRAFT_CUT=auto): Qwen3.8's head accepts ~3.4 of 3 drafts, the cut cost it 5.1% on cfl1
        // (ROCm) and 1.6% on pcbox; the draft count is now the launcher's per-model choice
        const char * dc_env = getenv("LLAMA_MOE_DRAFT_CUT");
        if (!no_alloc && hybrid && dc_env && strcmp(dc_env, "auto") == 0) {
            double slots = 0.0, total = 0.0;
            for (const group & g : groups) {
                slots += g.n_slots;
                total += (double) g.layers.size()*g.ref[0]->ne[2];
            }
            const double thr = getenv("LLAMA_MOE_DRAFT_COV") ? atof(getenv("LLAMA_MOE_DRAFT_COV")) : 0.50;
            if (total > 0.0 && slots/total < thr) {
#ifdef _WIN32
                _putenv_s("LLAMA_MOE_DRAFT_CUT", "1");
#else
                setenv("LLAMA_MOE_DRAFT_CUT", "1", 1);
#endif
                LLAMA_LOG_INFO("%s: the cache holds %.1f%% of the cached layers' experts (< %.0f%%): one draft token less per "
                    "verify step (LLAMA_MOE_DRAFT_CUT=1; =0 keeps the configured count)\n", __func__, 100.0*slots/total, 100.0*thr);
            }
        }

        if (!no_alloc) {
            for (const layer & l : layers) {
                if (l.ig >= 0) {
                    hot_n_expert = std::max(hot_n_expert, (int32_t) l.slot_map->ne[1]);   // FP4 hot set: hot layers have fewer
                }
            }
            if (const char * hs = getenv("LLAMA_MOE_HOT_SAVE"); hs && *hs && hot_n_expert > 0) {
                hot_save = hs;
                hot_count.assign(layers.size()*hot_n_expert, 0);
                for (group & g : groups) {
                    g.lru.hot = &hot_count;
                }
            }
            if (const char * hl = getenv("LLAMA_MOE_HOT_LIST"); hl && *hl && hot_n_expert > 0) {
                if (!getenv("LLAMA_MOE_HOT_VRAM") || atoi(getenv("LLAMA_MOE_HOT_VRAM")) != 0) {
                    fill_hot(hl);
                }
                if (arena_store) {
                    // store mode: the list's hottest experts read into the arena, not the page cache
                    std::ifstream f(hl);
                    std::vector<std::pair<int32_t, int32_t>> list;
                    for (long long il, e, n; f >> il >> e >> n; ) {
                        if (il >= 0 && il < (long long) layers.size() && layers[il].ig >= 0 && e >= 0 && e < layers[il].slot_map->ne[1]) {
                            list.push_back({ (int32_t) il, (int32_t) e });
                        }
                    }
                    const int64_t t0 = ggml_time_us();
                    const size_t n_rd = arena->preload(list);
                    const double dt = (ggml_time_us() - t0)/1e6;
                    LLAMA_LOG_INFO("llama_moe_cache: arena: %zu experts of the hot list read in %.1f s (%.2f GB/s)\n",
                        n_rd, dt, arena->bytes/1e9/std::max(dt, 1e-3));
                    arena->n_reads = arena->n_hits = arena->n_calls = 0;
                    arena->bytes = arena->t_us = 0.0;
                } else if (getenv("LLAMA_MOE_HOT_SYNC") && atoi(getenv("LLAMA_MOE_HOT_SYNC")) != 0) {
                    warm_hot(hl, true);
                } else {
                    hot_thread = std::thread([this, p = std::string(hl)] { warm_hot(p.c_str(), false); });
                }
            }
            if (arena_store) {
                fill_complement();
                arena->drop_page_cache();
            }
        }
        if (!no_alloc) {
            lend_select();   // after the fill: whether the experts are resident decides how much is lent
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // store mode: a prompt's experts of layer il that the VRAM cache does not hold, read into the arena (cold end) before
    // the copies and the CPU's prompt job read them; called once per layer and ubatch, after the backend's sync
    void prefill_arena(const ggml_tensor * w, const std::vector<bool> & used, bool fresh = false) {
        pf_arena_us = 0;
        if (!arena_store || !arena) {
            return;
        }
        wb_sync();
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        const layer & l = layers[il];
        if (l.ig < 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        const int32_t * slots = groups[l.ig].lru.slot_map[il];
        arena_need.clear();
        for (int32_t e = 0; e < (int32_t) used.size(); ++e) {
            if (used[e] && (slots == nullptr || slots[e] < 0)) {
                arena_need.push_back(e);
            }
        }
        const int64_t t0 = ggml_time_us();
        arena->ensure_cold(il, arena_need.data(), arena_need.size(), fresh);
        pf_arena_us = ggml_time_us() - t0;
    }

    // store mode: expert e of w in the arena, nullptr: read it from the mapping
    const uint8_t * arena_expert(const ggml_tensor * w, int64_t e) const {
        if (!arena_store || !arena) {
            return nullptr;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const int32_t il = it->second.il;
        const layer & l = layers[il];
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            if (l.experts[ip] == w) {
                return arena->get_ready(il, (int32_t) ip, (int32_t) e);
            }
        }
        return nullptr;
    }

    ~impl() {
        if (hot_thread.joinable()) {
            hot_stop.store(true);
            hot_thread.join();
        }
        if (!hot_save.empty()) {
            save_hot();
        }
        if (stats_f) {
            stats_t = 0;
            stats_tick();
            fclose(stats_f);
        }
        if (la_thread.joinable()) {
            la_wait_idle();
            la_job.store(-2);
            la_thread.join();
        }
        if (fh_thread.joinable()) {
            fetch_wait_helper();
            fh_job.store(-1, std::memory_order_release);
            fh_thread.join();
        }
        if (fb_backend) {
            ggml_backend_synchronize(fb_backend);
        }
        for (auto & r : fb_rounds) {
            fb_free_ev.push_back(r.ev);
        }
        for (ggml_backend_event_t e : fb_free_ev) {
            ggml_backend_event_free(e);
        }
        if (fe_event) {
            ggml_backend_event_free(fe_event);
        }
        if (up_ev) {
            ggml_backend_event_free(up_ev);
        }
        if (fb_event) {
            ggml_backend_event_free(fb_event);
        }
        if (fb_backend) {
            ggml_backend_free(fb_backend);
        }
        if (la_backend) {
            ggml_backend_synchronize(la_backend);
        }
        if (la_event) {
            ggml_backend_event_free(la_event);
        }
        if (la_backend) {
            ggml_backend_free(la_backend);
        }
        if (lt_backend) {
            ggml_backend_synchronize(lt_backend);
            ggml_backend_free(lt_backend);
            lt_backend = nullptr;
        }
        if (wb_backend) {
            ggml_backend_synchronize(wb_backend);
            if (wb_ev) { ggml_backend_event_free(wb_ev); wb_ev = nullptr; }
            if (wbup_ev) { ggml_backend_event_free(wbup_ev); wbup_ev = nullptr; }
            ggml_backend_free(wb_backend);
            wb_backend = nullptr;
        }
        if (as_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(as_mtx);
                as_exit = true;
            }
            as_cv.notify_all();
            as_thread.join();
        }
        if (ce_backend) {
            ggml_backend_synchronize(ce_backend);
            ggml_backend_free(ce_backend);
            ce_backend = nullptr;
        }
        if (rf_backend) {
            ggml_backend_synchronize(rf_backend);
            if (rf_ev) { ggml_backend_event_free(rf_ev); rf_ev = nullptr; }
            ggml_backend_free(rf_backend);
            rf_backend = nullptr;
        }
        if (as_backend) {
            ggml_backend_synchronize(as_backend);
            ggml_backend_free(as_backend);
            as_backend = nullptr;
        }
        if (db_thread.joinable()) {
            db_exit.store(true);
            db_thread.join();
        }
        if (worker.joinable()) {
            wait_cpu();
            job_layer.store(-2);
            worker.join();
        }
        pool_exit.store(true);
        for (auto & h : helpers) {
            h.join();
        }
        log_stats();
    }

    // LLAMA_MOE_CPU_PIN=1: the worker and the helpers are pinned one per physical core, interleaved over the L3 domains (CCDs),
    // so that a chiplet CPU's per-CCD memory links are used evenly; =<list> pins to the given CPUs in order (e.g. 0,8,1,9).
    // Unset on a hybrid CPU (Intel P + E cores, /sys/devices/cpu_atom): pinned to the P-cores' hardware threads, one per core
    // first and then the SMT siblings, and the thread count defaults to that many. The job is split evenly across threads, so
    // a slower E-core thread made every job wait for it (one expert, 14600KF: 12 threads on the P-cores 66 us, 13 unpinned
    // 100 us, memory floor 48 us); the E-cores keep the main thread, the HTTP server and the copies. =0: unpinned.
    std::vector<int> pin_cpus;
    bool pin_hybrid = false;
    static std::vector<int> cpu_list_parse(const std::string & l) { // "0-11,16" -> {0..11, 16}
        std::vector<int> r;
        for (size_t i = 0; i < l.size(); ) {
            int a = 0, b = 0, n = 0;
            if (sscanf(l.c_str() + i, "%d-%d%n", &a, &b, &n) == 2) {} else if (sscanf(l.c_str() + i, "%d%n", &a, &n) == 1) { b = a; } else break;
            for (int c = a; c <= b; ++c) r.push_back(c);
            i += n; if (i < l.size() && l[i] == ',') ++i; else break;
        }
        return r;
    }
    std::vector<int> pin_list() {
        std::vector<int> res;
#ifdef __linux__
        const char * e = getenv("LLAMA_MOE_CPU_PIN");
        if (e != nullptr && strcmp(e, "0") == 0) {
            return res;
        }
        if (e == nullptr) {
            std::ifstream fa("/sys/devices/cpu_atom/cpus"), fc("/sys/devices/cpu_core/cpus");
            std::string la, lc;
            if (!fa || !fc || !std::getline(fa, la) || !std::getline(fc, lc) || cpu_list_parse(la).empty()) {
                return res; // not a hybrid CPU: unpinned, as before
            }
            cpu_set_t set;
            CPU_ZERO(&set);
            if (sched_getaffinity(0, sizeof(set), &set) != 0) {
                return res;
            }
            std::vector<int> second;
            std::set<int> seen;
            for (int c : cpu_list_parse(lc)) {
                if (c < 0 || c >= CPU_SETSIZE || !CPU_ISSET(c, &set)) continue;
                std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
                std::string l; std::getline(f, l);
                const int core = atoi(l.c_str());
                (seen.insert(core).second ? res : second).push_back(c);
            }
            if (llama_moe_cpu_limit((int) CPU_COUNT(&set)) < (int) CPU_COUNT(&set)) {
                return {};   // fewer cores' worth of time than CPUs: n_threads, unpinned
            }
            res.insert(res.end(), second.begin(), second.end());
            pin_hybrid = res.size() >= 2;
            if (!pin_hybrid) res.clear();
            return res;
        }
        if (strchr(e, ',') != nullptr) {
            for (const char * p = e; *p; ) {
                res.push_back(atoi(p));
                p = strchr(p, ',');
                if (p == nullptr) break;
                p++;
            }
            return res;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) != 0) {
            return res;
        }
        auto read = [](const std::string & path) { std::ifstream f(path); std::string v; std::getline(f, v); return v; };
        auto first = [](const std::string & list) { return atoi(list.c_str()); };
        std::map<std::string, std::vector<int>> groups; // L3 domain -> first sibling of each core
        std::set<int> seen;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) continue;
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
            const int core = first(read(base + "/topology/thread_siblings_list"));
            if (seen.count(core)) continue;
            seen.insert(core);
            groups[read(base + "/cache/index3/shared_cpu_list")].push_back(core);
        }
        for (size_t i = 0; ; ++i) {
            bool any = false;
            for (auto & g : groups) {
                if (i < g.second.size()) { res.push_back(g.second[i]); any = true; }
            }
            if (!any) break;
        }
#elif defined(_WIN32)
        // Windows: opt-in (LLAMA_MOE_CPU_PIN=1), same policy as Linux for hybrid CPUs (P-core hardware threads, first sibling
        // of each core first), from the CPU sets' EfficiencyClass (higher = faster core); =a,b,c an explicit list. Off by
        // default: on the i7-1360P laptop (28 W) 8 pinned P-core threads tied unpinned (12.5 vs 12.3-13.1 tok/s) and 4
        // lost (11.6); with power throttling off (above) Windows already keeps the threads off the E-cores.
        // Processor group 0 only (machines with more than 64 hardware threads stay unpinned)
        const char * e = getenv("LLAMA_MOE_CPU_PIN");
        if (e == nullptr || strcmp(e, "0") == 0) {
            return res;
        }
        if (e != nullptr && strchr(e, ',') != nullptr) {
            for (const char * p = e; *p; ) {
                res.push_back(atoi(p));
                p = strchr(p, ',');
                if (p == nullptr) break;
                p++;
            }
            return res;
        }
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        if (len == 0) {
            return res;
        }
        std::vector<char> buf(len);
        if (!GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION) buf.data(), len, &len, GetCurrentProcess(), 0)) {
            return res;
        }
        struct lp { int cpu, core, cls; };
        std::vector<lp> lps;
        int cls_min = 255, cls_max = 0;
        for (ULONG off = 0; off < len; ) {
            const auto * info = (const SYSTEM_CPU_SET_INFORMATION *) (buf.data() + off);
            if (info->Type == CpuSetInformation && info->CpuSet.Group == 0) {
                const int cls = info->CpuSet.EfficiencyClass;
                lps.push_back({ (int) info->CpuSet.LogicalProcessorIndex, (int) info->CpuSet.CoreIndex, cls });
                cls_min = std::min(cls_min, cls);
                cls_max = std::max(cls_max, cls);
            }
            off += info->Size;
        }
        if (cls_max == cls_min) {
            return res; // not a hybrid CPU: unpinned, as before
        }
        std::vector<int> second;
        std::set<int> seen;
        for (const lp & l : lps) {
            if (l.cls != cls_max) continue;
            (seen.insert(l.core).second ? res : second).push_back(l.cpu);
        }
        res.insert(res.end(), second.begin(), second.end());
        pin_hybrid = res.size() >= 2;
        if (!pin_hybrid) res.clear();
#endif
        return res;
    }
    void pin_self(int ith) {
#ifdef __linux__
        if (ith < (int) pin_cpus.size()) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpus[ith], &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
#elif defined(_WIN32)
        if (ith < (int) pin_cpus.size() && pin_cpus[ith] >= 0 && pin_cpus[ith] < 64) {
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << pin_cpus[ith]);
        }
#endif
    }

    // a job still scoring is cancelled (a late prefetch would only delay the layer it was for); one already
    // giving out slots is waited for, that part is short
    void la_wait_idle() {
        if (!la_busy.load(std::memory_order_acquire)) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        la_cancel.store(true, std::memory_order_release);
        LC_SPIN_WHILE(la_busy.load(std::memory_order_acquire));
        la_cancel.store(false, std::memory_order_relaxed);
        t_la_wait_us += ggml_time_us() - t0;
    }

    static float la_dot(const float * a, const float * b, int64_t n) {
        static const auto fn = la_dot_select();
        return fn(a, b, n);
    }

    // before the compute stream touches the banks again: it waits for the prefetch uploads (called with mtx held, after la_wait_idle)
    void la_join(ggml_backend_t backend) {
        if (la_pending) {
            ggml_backend_event_wait(backend, la_event);
            la_pending = false;
            for (const auto & p : la_pend_list) {
                la_pend[p.first][p.second] = 0;
            }
            la_pend_list.clear();
            n_la_joins++;
        }
    }

    // lazy join: wait only if one of the slots is still being written
    template <typename F>
    void la_join_if(ggml_backend_t backend, int32_t ig, F slots_of) {
        if (!la_pending) {
            return;
        }
        if (!la_lazy) {
            la_join(backend);
            return;
        }
        bool hit = false;
        slots_of([&](int32_t s) { hit = hit || (s >= 0 && la_pend[ig][s]); });
        if (hit) {
            la_join(backend);
        }
    }

    void la_loop() {
        for (;;) {
            int32_t tl;
            idle_wait([&] { return (tl = la_job.load(std::memory_order_acquire)) != -1; });
            if (tl == -2) {
                return;
            }
            const int64_t t0 = ggml_time_us();
            const layer & lt = layers[tl];
            const int64_t n_expert = groups[lt.ig].lru.n_expert;
            const int64_t n_tok = (int64_t) la_ids.size()/la_k;
            // per expert: tokens that have it in their predicted top la_k, best rank
            std::vector<int32_t> cnt(n_expert, 0), best(n_expert, 1 << 30);
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t r = 0; r < la_k; ++r) {
                    const int32_t e = la_ids[t*la_k + r];
                    if (e < 0 || e >= n_expert) continue;
                    cnt[e]++;
                    best[e] = std::min<int32_t>(best[e], (int32_t) r);
                }
            }
            std::vector<int32_t> cand;
            for (int64_t e = 0; e < n_expert; ++e) {
                if (cnt[e] > 0) cand.push_back((int32_t) e);
            }
            std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : best[a] < best[b]; });

            std::vector<moe_cache_lru::fill> fills;
            if (la_cancel.load(std::memory_order_acquire)) {
                n_la_cancelled++;
                cand.clear();
            }
            {
                std::lock_guard<std::mutex> lock(mtx);
                group & g = groups[lt.ig];
                moe_cache_lru & lru = g.lru;
                int32_t * slots = lru.slot_map[tl];
                for (int32_t e : cand) {
                    if ((int) fills.size() >= la_budget) break;
                    if (slots[e] >= 0) continue;
                    const int32_t s = lru.victim();
                    // the slots of the layer that is running are not evicted
                    if (s < 0 || (lru.key_of[s] >= 0 && lru.key_of[s] / lru.n_expert == la_src)) {
                        n_la_skipped++;
                        break;
                    }
                    if (lru.key_of[s] >= 0) {
                        lru.slot_map[lru.key_of[s] / lru.n_expert][lru.key_of[s] % lru.n_expert] = -1;
                    }
                    lru.key_of[s] = tl*lru.n_expert + e;
                    slots[e] = s;
                    lru.touch(s);
                    la_mark[lt.ig][s] = tl*lru.n_expert + e + 1;
                    la_pend[lt.ig][s] = 1;
                    la_pend_list.push_back({ lt.ig, s });
                    fills.push_back({ e, s });
                }
                for (const auto & f : fills) {
                    for (size_t ip = 0; ip < lt.experts.size(); ++ip) {
                        const ggml_tensor * w = lt.experts[ip];
                        const size_t esz = w->nb[2];
                        ggml_backend_tensor_set_async(la_backend, g.banks[ip], (const uint8_t *) w->data + f.expert*esz, f.slot*esz, esz);
                    }
                }
                if (!fills.empty()) {
                    ggml_backend_event_record(la_event, la_backend);
                    la_pending = true;
                }
                n_la_issued += fills.size();
                n_la_jobs++;
                stats_small.bytes += 0; // uploads are counted in n_la_issued
            }
            t_la_us += ggml_time_us() - t0;
            la_job.store(-1, std::memory_order_relaxed);
            la_busy.store(false, std::memory_order_release);
        }
    }

    // the idle-time copy queue (see fq_on): issued by the worker after the layer's job, or by the caller if the job ended first
    void fq_issue() {
        int exp = 1;
        if (!fq_st.compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
            return;
        }
        // the side stream already waits for the layer's uploads (queued by the plan, see fq_up_ev)
        for (const fq_copy & c : fq_list) {
            group & g = groups[c.ig];
            const layer & ln = layers[c.il];
            for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
                const ggml_tensor * w = ln.experts[ip];
                const size_t esz = w->nb[2];
                ggml_backend_tensor_set_async(fq_backend, g.banks[ip], (const uint8_t *) w->data + (size_t) c.e*esz, (size_t) c.slot*esz, esz);
            }
        }
        ggml_backend_event_record(fq_ev, fq_backend);
        fq_st.store(3, std::memory_order_release);
    }
    // before any plan (or slot lending): the queue is issued and the compute stream (or the host) waits for it
    void fq_flush(ggml_backend_t be, bool host) {
        if (!fq_on) return;
        int st = fq_st.load(std::memory_order_acquire);
        if (st == 1) {
            fq_issue();
            n_fq_self++;
        }
        LC_SPIN_WHILE((st = fq_st.load(std::memory_order_acquire)) == 2);
        if (st == 3) {
            if (host) ggml_backend_synchronize(fq_backend); else ggml_backend_event_wait(be, fq_ev);
            fq_st.store(0, std::memory_order_release);
        }
    }

    // the worker, after a layer's CPU job: the early copy requested by that layer's plan (see ea_on)
    void ea_issue() {
        int exp = 1;
        if (!ea_st.compare_exchange_strong(exp, 2, std::memory_order_acq_rel)) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        group & g = groups[ea_g];
        const layer & ln = layers[ea_tl];
        // the side stream already waits for the uploads of the layer whose job just ended (queued by the plan, see ea_up_ev)
        for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
            const ggml_tensor * w = ln.experts[ip];
            const size_t esz = w->nb[2];
            ggml_backend_tensor_set_async(ea_backend, g.banks[ip], (const uint8_t *) w->data + (size_t) ea_e*esz, (size_t) ea_spare[ea_g]*esz, esz);
        }
        ggml_backend_event_record(ea_ev, ea_backend);
        n_ea_issued++;
        t_ea_issue_us += ggml_time_us() - t0;
        ea_st.store(3, std::memory_order_release);
    }

    void worker_loop() {
        pin_self(0);
        for (;;) {
            int32_t il;
            idle_wait([&] { return (il = job_layer.load(std::memory_order_acquire)) != -1; });
            if (il == -2) {
                return;
            }
            bool pr = false;
            bool ea_do = false;
            bool fq_do = false;
            yc_step();
            for (;;) {
                compute_cpu(layers[il]);
                if (layers[il].pf_job) {
                    post_pf_out(layers[il]);
                } else if (flag_mode) {
                    const int64_t tq = ggml_time_us();
                    post_cpu_out(layers[il]);
                    t_ph[5] += ggml_time_us() - tq;
                }
                // FP4 hot set: the hot layer's job queued while this one ran (merged lookup); the check and the done mark are
                // one critical section, or a job queued between them is never run (the GPU then waits on its flag until the
                // next job or the timeout: epyc VQ2 single split, 6 timeouts and 7 ms per layer call)
                std::lock_guard<std::mutex> lk(job_mtx);
                if (job_next >= 0) {
                    il = job_next;
                    job_next = -1;
                    job_layer.store(il, std::memory_order_relaxed);
                    continue;
                }
                pr = preread && pr_ready.exchange(false, std::memory_order_relaxed) && !layers[il].pf_job;
                ea_do = ea_on && ea_st.load(std::memory_order_acquire) == 1 && ea_src == il;
                fq_do = fq_on && fq_st.load(std::memory_order_acquire) == 1 && fq_src == il;
                if (pr) {
                    pr_running.store(true, std::memory_order_release); // before job_done: the callback that sees it done waits for this
                }
                job_layer.store(-1, std::memory_order_relaxed);
                job_done.store(true, std::memory_order_release);
                break;
            }
            if (ea_do) {
                ea_issue();
            }
            if (fq_do) {
                fq_issue();
            }
            if (pr) {
                run_preread();
                pr_running.store(false, std::memory_order_release);
            }
        }
    }

    // reads the pre-read chunks with the pool until done or a new job is posted
    void run_preread() {
        const int64_t t0 = ggml_time_us();
        const int64_t n = (int64_t) pr_chunks.size();
        std::atomic<bool> aborted{false};
        pool_run([&](int) {
            uint64_t acc = 0;
            for (int64_t i; (i = pool_next.fetch_add(1, std::memory_order_relaxed)) < n; ) {
                if (job_layer.load(std::memory_order_relaxed) != -1 || pr_stop.load(std::memory_order_relaxed)) {
                    aborted.store(true, std::memory_order_relaxed);
                    break;
                }
                const uint64_t * p = (const uint64_t *) pr_chunks[i].first;
                const size_t m = pr_chunks[i].second / 8;
                for (size_t j = 0; j < m; j += 8) {
                    acc += p[j];
                }
            }
            pr_sink = pr_sink + acc;
        });
        n_pr_jobs++;
        n_pr_aborted += aborted.load();
        pr_bytes += (double) std::min<int64_t>(pool_next.load(), n) * (double) pr_chunk;
        t_pr_us += ggml_time_us() - t0;
    }

    // after the spin phase of a waiting loop: yield during the first second without work (decode keeps the wake-up immediate),
    // then sleep on every pass (200 us, 1 ms after 10 s) so an idle server costs no CPU (issue #2: the old loop slept only one
    // pass in 1024 and yielded in the others, ~0.5 core per thread in sched_yield while idle)
    static void idle_pause(std::chrono::steady_clock::time_point t_idle) {
        const auto idle = std::chrono::steady_clock::now() - t_idle;
        if (idle < std::chrono::seconds(1)) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(idle < std::chrono::seconds(10) ? std::chrono::microseconds(200) : std::chrono::microseconds(1000));
        }
    }

    // spin until ready() (a new job), then idle_pause
    template <typename F>
    static void idle_wait(F ready) {
        int64_t spins = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (!ready()) {
            if (++spins < 4096) {
                continue;
            }
            idle_pause(t0);
        }
    }

    // unpinned CPU threads keep off the main thread's core. With as many of them as cores two threads share one, and the scheduler leaves it
    // that way: a CPU thread beside the main thread (which feeds the GPU) cost Qwen4 3% of decode and 25 ms of a 100-token prompt (i5-12400F,
    // 5070 Ti), two CPU threads side by side cost nothing. LLAMA_MOE_CPU_YIELD_CORE=0: off
    std::vector<int>  yc_core;             // CPU -> core, empty: off
    std::atomic<int>  yc_main{-1};         // the main thread's core, noted once per ubatch
    std::atomic<size_t> n_yc_moves{0};
    void yc_init() {
#ifdef __linux__
        cpu_set_t set;
        CPU_ZERO(&set);
        if (!pin_cpus.empty() || (getenv("LLAMA_MOE_CPU_YIELD_CORE") && atoi(getenv("LLAMA_MOE_CPU_YIELD_CORE")) == 0) ||
                sched_getaffinity(0, sizeof(set), &set) != 0) {
            return;
        }
        std::vector<int> core(CPU_SETSIZE, -1);
        std::set<int> cores;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) continue;
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            std::string l;
            if (!std::getline(f, l) || l.empty()) return;
            core[c] = atoi(l.c_str());
            cores.insert(core[c]);
        }
        if (cores.size() >= 3) {
            yc_core = std::move(core);
        }
#endif
    }
    void yc_note_main() {
#ifdef __linux__
        if (!yc_core.empty()) {
            const int c = sched_getcpu();
            yc_main.store(c >= 0 && c < (int) yc_core.size() ? yc_core[c] : -1, std::memory_order_relaxed);
        }
#endif
    }
    // a CPU thread, before its part of a job
    void yc_step() {
#ifdef __linux__
        const int m = yc_main.load(std::memory_order_relaxed);
        if (m < 0) {
            return;
        }
        const int c = sched_getcpu();
        if (c < 0 || c >= (int) yc_core.size() || yc_core[c] != m) {
            return;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int i = 0; i < (int) yc_core.size(); ++i) {
            if (yc_core[i] >= 0 && yc_core[i] != m) CPU_SET(i, &set);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        n_yc_moves.fetch_add(1, std::memory_order_relaxed);
#endif
    }

    void helper_loop(int ith) {
        pin_self(ith);
        uint64_t seen = 0;
        for (;;) {
            uint64_t e = 0;
            idle_wait([&] { return pool_exit.load(std::memory_order_relaxed) || (e = pool_epoch.load(std::memory_order_acquire)) != seen; });
            if (pool_exit.load()) {
                return;
            }
            seen = e;
            yc_step();
            pool_fn(ith);
            pool_done.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    // LLAMA_MOE_CPU_PROF=1 (measurement): per thread, when it started a decode job's gate/up (1) and down (2) phase after the
    // phase was posted, how long it worked, and how far its end was from the last thread's end (the others' wait)
    int prof_ph = 0;
    static constexpr int PROF_T = 64;
    int64_t prof_s[PROF_T] = {}, prof_e[PROF_T] = {};
    double  prof_lag[4][PROF_T] = {}, prof_busy[4][PROF_T] = {}, prof_idle[4][PROF_T] = {}, prof_wall[4] = {}, prof_lagmax[4] = {};
    size_t  prof_n[4] = {}, prof_exp = 0, prof_pairs = 0, prof_jobs = 0;
    static int64_t prof_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    // runs fn(ith) on the worker (ith 0) and every helper, returns when all are done
    void pool_run(std::function<void(int)> fn) {
        static const bool prof = getenv("LLAMA_MOE_CPU_PROF") && atoi(getenv("LLAMA_MOE_CPU_PROF")) != 0;
        const int ph = prof && !guest && (int) helpers.size() < PROF_T ? prof_ph : 0;
        const int64_t pt0 = ph ? prof_now() : 0;
        if (ph) {
            pool_fn = [this, f = std::move(fn)](int ith) { const int64_t a = prof_now(); f(ith); prof_s[ith] = a; prof_e[ith] = prof_now(); };
        } else {
            pool_fn = std::move(fn);
        }
        pool_next.store(0, std::memory_order_relaxed);
        pool_done.store(0, std::memory_order_relaxed);
        if (guest) {
            pool_active.store(true, std::memory_order_seq_cst);
        }
        pool_epoch.fetch_add(1, std::memory_order_acq_rel);
        pool_fn(0);
        const int n = (int) helpers.size();
        LC_SPIN_WHILE(pool_done.load(std::memory_order_acquire) < n);
        if (ph) {
            const int nt = (int) helpers.size() + 1;
            int64_t emax = 0, lmax = 0;
            for (int i = 0; i < nt; ++i) { emax = std::max(emax, prof_e[i]); lmax = std::max(lmax, prof_s[i] - pt0); }
            for (int i = 0; i < nt; ++i) {
                prof_lag[ph][i]  += (prof_s[i] - pt0)*1e-3;
                prof_busy[ph][i] += (prof_e[i] - prof_s[i])*1e-3;
                prof_idle[ph][i] += (emax - prof_e[i])*1e-3;
            }
            prof_wall[ph]   += (emax - pt0)*1e-3;
            prof_lagmax[ph] += lmax*1e-3;
            prof_n[ph]++;
        }
        if (guest) {
            // a guest that saw the phase active is still inside pool_fn: wait for it before the next phase reuses pool_fn
            pool_active.store(false, std::memory_order_seq_cst);
            LC_SPIN_WHILE(guest_in.load(std::memory_order_seq_cst) != 0);
        }
    }

    // the calling thread works on the running CPU job's phases until the job is done (LLAMA_MOE_CPU_GUEST)
    void pool_help() {
        lc_spin_watch sw("!job_done (pool_help)", __LINE__);
        while (!job_done.load(std::memory_order_acquire)) {
            sw.tick();
            if (!pool_active.load(std::memory_order_seq_cst)) {
                continue;
            }
            guest_in.fetch_add(1, std::memory_order_seq_cst);
            if (pool_active.load(std::memory_order_seq_cst)) {
                pool_fn((int) helpers.size() + 1);
                n_guest_items++;
            }
            guest_in.fetch_sub(1, std::memory_order_seq_cst);
        }
    }

    void wait_cpu() {
        LC_SPIN_WHILE(!job_done.load(std::memory_order_acquire));
    }

    // skip slots need the CUDA/HIP MMVQ kernel (it gives 0 for them); other backends keep the zero slots
    // the most tokens a decode ubatch may have for the skip slots: MMVQ's MUL_MAT_ID batch limit over the cached expert
    // types (both MMVQ kernels give 0 for a skip slot; MMQ does not know them)
    int skip_max = -1;
    int skip_batch() {
        if (skip_max < 0) {
            skip_max = 1;
            ggml_backend_dev_t dev = devices.empty() ? nullptr : ggml_backend_get_device(devices[0].backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto fmax = reg ? (int (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_fetch_max_batch") : nullptr;
            if (fmax != nullptr && !bindings.empty()) {
                int m = 8;
                for (const auto & [w, b] : bindings) {
                    m = std::min(m, fmax((int) w->type));
                }
                skip_max = std::max(1, m);
            }
            if (getenv("LLAMA_MOE_SKIP_MT") && atoi(getenv("LLAMA_MOE_SKIP_MT")) == 0) {
                skip_max = 1;   // single-token decode only (before 2026-11-24)
            }
        }
        return skip_max;
    }

    bool skip_ok(ggml_backend_t be) {
        if (skip_mode < 0) {
            skip_mode = !getenv("LLAMA_MOE_SKIP") || atoi(getenv("LLAMA_MOE_SKIP")) != 0 ? 1 : 0;
        }
        if (skip_mode == 0 || be == nullptr) {
            return false;
        }
        const char * n = ggml_backend_name(be);
        return strncmp(n, "CUDA", 4) == 0 || strncmp(n, "ROCm", 4) == 0 || strncmp(n, "HIP", 3) == 0;
    }

    // the link speed for the share rule: uploads of 8 experts of the first cached layer into its first slots (empty at start)
    void probe_link() {
        for (const group & g : groups) {
            if (g.n_slots < 8 || g.layers.empty()) {
                continue;
            }
            const layer & l = layers[g.layers[0]];
            ggml_backend_t be = devices[g.id].backend;
            expert_bytes = 0.0;
            for (const ggml_tensor * t : l.experts) {
                expert_bytes += t->nb[2];
            }
            double best = 0.0;
            for (int rep = 0; rep < 4; ++rep) {
                const int64_t t0 = ggml_time_us();
                size_t bytes = 0;
                // store mode: the uploads read the arena (pinned), not the mapping (pageable after the page cache drop:
                // pcbox1 32 GB + 5090 probed 17 GB/s vs 42.6 from pinned memory, and the rule gave the CPU 75% of the misses)
                const uint8_t * src_arena = arena_store && arena && arena->base ? arena->base : nullptr;
                size_t off_arena = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_backend_tensor_set_async(be, g.banks[ip], src_arena ? src_arena + off_arena : (const uint8_t *) w->data, 0, 8*w->nb[2]);
                    off_arena += 8*w->nb[2];
                    bytes += 8*w->nb[2];
                }
                ggml_backend_synchronize(be);
                const double gbs = bytes/(double) std::max<int64_t>(1, ggml_time_us() - t0)/1e3;
                best = rep > 0 ? std::max(best, gbs) : 0.0; // the first one warms up
            }
            link_gbs = best;
            LLAMA_LOG_INFO("%s: hybrid share rule: link %.1f GB/s, share = L/(L + %.2f*R) from the CPU's measured rate\n", __func__, link_gbs, rule_k);
            return;
        }
    }

    // the layer's experts can be computed by the CPU (set_hybrid_layer's conditions apart from the graph's)
    bool hybrid_layer_ok(int32_t il) const {
        const layer & l = layers[il];
        return hybrid && l.cpu_out != nullptr && l.down != nullptr && (l.gate_up || (l.up && l.gate)) && cpu_can(l, l.act);
    }

    // the CPU path can compute the layer with this activation: biases and the gpt-oss activation only in the kernel
    bool cpu_can(const layer & l, llama_moe_cache::act_type act) const {
        const bool biased = l.b_up || l.b_gate || l.b_down || l.b_gate_up;
        return l.bias_ok && (use_kernel || (!biased && act != llama_moe_cache::ACT_SWIGLU_OAI));
    }

    ggml_tensor * doorbell_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids, ggml_tensor * x, ggml_tensor * w, int64_t n_tokens, int64_t n_used) const {
        if (!doorbell || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layers[il].db == nullptr) {
            return nullptr;
        }
        const layer & l = layers[il];
        const_cast<layer &>(l).db_out = nullptr;
        if (n_tokens < 1 || n_tokens > db_max_tok || n_used > n_expert_used ||
                std::min(n_tokens*n_used, l.slot_map->ne[1]) > groups[l.ig].n_act) {
            return nullptr;
        }
        if (x == nullptr || w == nullptr || !hybrid_layer_ok(il)) {
            x = w = nullptr;
        }
        ggml_tensor * pred = nullptr;
        if (preread && x != nullptr && l.la_pred != nullptr && ggml_nelements(l.la_pred) <= db_max_tok*64 &&
                ((const ggml_moe_db *) l.db->data)->pad[1] != 0) {
            pred = l.la_pred;
        }
        ggml_tensor * db = ggml_moe_doorbell(ctx, ids, x, w, pred, (ggml_moe_db *) l.db->data, (int) n_used);
        const_cast<layer &>(l).db_out = db;
        return db;
    }

    void db_loop() {
        // LLAMA_MOE_DB_PIN=<cpu> (diagnostic): the doorbell thread on one CPU (e.g. an E-core beside the P-core pool);
        // LLAMA_MOE_DB_SPIN=1: it never yields or sleeps (busy-waits the whole time)
#ifdef __linux__
        if (const char * pc = getenv("LLAMA_MOE_DB_PIN")) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(atoi(pc), &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            LLAMA_LOG_INFO("llama_moe_cache: doorbell thread pinned to CPU %d\n", atoi(pc));
        }
#endif
        static const bool db_spin = getenv("LLAMA_MOE_DB_SPIN") && atoi(getenv("LLAMA_MOE_DB_SPIN")) != 0;
        int64_t spins = 0;
        auto t_idle = std::chrono::steady_clock::now();
        while (!db_exit.load(std::memory_order_relaxed)) {
            bool any = false;
            for (int32_t il : db_layers) {
                volatile ggml_moe_db * h = (volatile ggml_moe_db *) layers[il].db->data;
                if (h->req != h->ack) {
                    db_service(il);
                    any = true;
                }
            }
            if (any) {
                spins = 0;
                yc_step();   // after the answers: they do not wait for it
                continue;
            }
            if (++spins < 4096 || db_spin) {
                continue;
            }
            if (spins == 4096) {
                t_idle = std::chrono::steady_clock::now();
            }
            idle_pause(t_idle);
        }
    }

    // background admission: claim victims for the layer's most-selected CPU experts (l.cpu_experts, most tokens first);
    // called with mtx held, after the answer. A victim is unmapped now (no later answer points at it) and published by
    // as_loop once its copy is done; the slots answered for this layer (in use by the GPU) are never taken
    void as_claim(int32_t il, const layer & l, group & g) {
        moe_cache_lru & lru = g.lru;
        const int32_t n_exp = lru.n_expert;
        std::vector<as_job> jobs;
        for (int32_t e : l.cpu_experts) {
            if ((int) jobs.size() >= db_async) break;
            const int32_t key = il*n_exp + e;
            if (as_pend[l.ig][key] || lru.slot_map[il][e] >= 0) continue;
            const int32_t s = lru.victim();
            if (s < 0) break;
            const int32_t vk = lru.key_of[s];
            if (vk >= 0 && vk / n_exp == il) break; // the running layer's slots stay
            if (vk >= 0) {
                lru.slot_map[vk / n_exp][vk % n_exp] = -1;
                lru.key_of[s] = -1;
            }
            lru.touch(s); // to the MRU end: not claimed again while in flight
            as_pend[l.ig][key] = 1;
            jobs.push_back({ l.ig, il, e, s });
        }
        if (!jobs.empty()) {
            n_as_claimed += jobs.size();
            {
                std::lock_guard<std::mutex> lk(as_mtx);
                as_queue.insert(as_queue.end(), jobs.begin(), jobs.end());
            }
            as_cv.notify_one();
        }
    }

    // a swap round (the admission thread, at a window's start): per slot group, the K most-routed experts not in VRAM against
    // the least-routed resident ones whose slots no answer of this or the previous window used; a pair swaps when the newcomer's
    // count is higher. The victims are unmapped at once (their lookups go to the CPU until the copy is published)
    // jobs: taken from the queue under generation gen; returns the generation of the jobs after the round
    uint64_t sw_plan(std::vector<as_job> & jobs, uint64_t gen) {
        std::lock_guard<std::mutex> lock(mtx);
        if (as_gen.load(std::memory_order_acquire) != gen) {
            // the slot layout changed after the jobs were taken: drop them, plan under the new one
            for (const as_job & j : jobs) {
                as_pend[j.ig][j.il*groups[j.ig].lru.n_expert + j.e] = 0;
                sw_spend[j.ig][j.s] = 0;
                n_as_stale++;
            }
            jobs.clear();
            gen = as_gen.load(std::memory_order_acquire);
        }
        if (lend_out) {
            return gen;   // slots are lent to a prompt: no round
        }
        n_sw_rounds++;
        if (db_devplan) {
            std::vector<std::pair<as_job, int64_t>> keep;
            for (const auto & d : sw_defer) {
                if (d.second + 2 <= sw_win) jobs.push_back(d.first); else keep.push_back(d);
            }
            sw_defer.swap(keep);
        }
        // several tokens a window (drafts) reach the swap threshold at once, and a small cache then churned: 37-48 swaps a round, each
        // ~2 MB from the RAM the CPU experts read. 0.97 -> 5-10 swaps: 8 GB card 31.9 -> 34.3 rounds/s, 6 GB 24.9 -> 26.0; no draft
        // lost 2.5% with 0.95, 16 GB cards were even (2026-12-25)
        float decay = sw_decay;
        // drafts count as in use when two of the last 64 windows had several tokens (a prompt's last tokens alone make one): with
        // drafts of varying length some windows have none, and the fast fading in those alone doubled the swaps (12 -> 25 a round,
        // same speed, 2026-12-26)
        if (sw_decay_auto && sw_win - sw_multi2 < 64) {
            size_t n_res = 0, n_all = 0;
            for (const group & g : groups) {
                n_res += (size_t) g.n_act;
                n_all += g.layers.size()*(size_t) g.lru.n_expert;
            }
            if (n_res*10 < n_all*4) {
                decay = 0.97f;
            }
        }
        for (auto & c : sw_cnt) { for (float & v : c) { v *= decay; } }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            const int32_t n_exp = lru.n_expert;
            const std::vector<float> & cnt = sw_cnt[ig];
            std::vector<std::pair<float, int32_t>> cand;   // (count, key) not resident, not pending
            for (size_t k = 0; k < cnt.size(); ++k) {
                if (cnt[k] <= 0.0f) continue;
                const int32_t il = (int32_t) (k / n_exp), e = (int32_t) (k % n_exp);
                if (lru.slot_map[il] == nullptr || lru.slot_map[il][e] >= 0 || as_pend[ig][k]) continue;
                cand.push_back({ cnt[k], (int32_t) k });
            }
            if (cand.empty()) continue;
            const size_t kc = std::min(cand.size(), (size_t) db_swap);
            std::partial_sort(cand.begin(), cand.begin() + kc, cand.end(), [](auto & a, auto & b) { return a.first > b.first; });
            std::vector<std::pair<float, int32_t>> vict;   // (count, slot) resident, not used in this or the previous window
            for (int32_t sl = 0; sl < g.n_act; ++sl) {   // KV on demand: the live slots
                const int32_t k = lru.key_of[sl];
                if (sw_spend[ig][sl]) continue;
                if (k < 0) {
                    vict.push_back({ -1.0f, sl });   // empty: first
                    continue;
                }
                if (sw_used[ig][sl] >= sw_win - 1) continue;
                vict.push_back({ cnt[k], sl });
            }
            const size_t kv = std::min(vict.size(), kc);
            std::partial_sort(vict.begin(), vict.begin() + kv, vict.end(), [](auto & a, auto & b) { return a.first < b.first; });
            // hysteresis (LLAMA_MOE_DB_SWAP_RATIO, _MIN): a newcomer replaces a resident expert only with a clearly higher count
            // (an empty slot: see _FILL); without it the tier churned ~106 swaps a window vs Basalt's ~10
            static const float sw_ratio = getenv("LLAMA_MOE_DB_SWAP_RATIO") ? (float) atof(getenv("LLAMA_MOE_DB_SWAP_RATIO")) : 1.0f;
            static const float sw_min   = getenv("LLAMA_MOE_DB_SWAP_MIN")   ? (float) atof(getenv("LLAMA_MOE_DB_SWAP_MIN"))   : 0.0f;
            for (size_t i = 0; i < kv; ++i) {
                // an empty slot takes any expert just missed (LLAMA_MOE_DB_SWAP_FILL, 0: _MIN too): a cold cache filled over ~10 requests
                // otherwise (Qwen4 on 16 GB, first 5 GSM8K answers 99 vs 138 tok/s with a start list)
                static const float sw_fill = getenv("LLAMA_MOE_DB_SWAP_FILL") ? (float) atof(getenv("LLAMA_MOE_DB_SWAP_FILL")) : 0.5f;
                if (cand[i].first < (vict[i].first < 0.0f && sw_fill > 0.0f ? std::min(sw_fill, sw_min) : sw_min)) break;
                if (vict[i].first >= 0.0f && cand[i].first <= vict[i].first*sw_ratio) break;
                const int32_t sl = vict[i].second;
                const int32_t vk = lru.key_of[sl];
                if (vk >= 0) {
                    lru.slot_map[vk / n_exp][vk % n_exp] = -1;
                    lru.key_of[sl] = -1;
                }
                lru.touch(sl);
                sw_spend[ig][sl] = 1;
                const int32_t k = cand[i].second;
                as_pend[ig][k] = 1;
                if (db_devplan && vk >= 0) {
                    sw_defer.push_back({ { (int32_t) ig, k / n_exp, k % n_exp, sl }, sw_win });
                } else {
                    jobs.push_back({ (int32_t) ig, k / n_exp, k % n_exp, sl });
                }
                n_sw_swaps++;
            }
        }
        n_as_claimed += jobs.size();
        return gen;
    }

    void as_loop() {
        std::vector<as_job> jobs;
        for (;;) {
            uint64_t gen;
            {
                std::unique_lock<std::mutex> lk(as_mtx);
                as_cv.wait(lk, [&] { return as_exit || !as_queue.empty() || sw_round.load(std::memory_order_acquire); });
                if (as_exit) {
                    return;
                }
                jobs.swap(as_queue);
                as_queue.clear();
                gen = as_gen.load(std::memory_order_acquire);
            }
            if (db_swap > 0 && sw_round.exchange(false, std::memory_order_acq_rel)) {
                gen = sw_plan(jobs, gen);
            }
            if (jobs.empty()) {
                continue;
            }
            const int64_t t0 = ggml_time_us();
            std::unique_lock<std::mutex> lk_copy(as_copy_mtx);
            const bool layout_ok = as_gen.load(std::memory_order_acquire) == gen;
            for (const as_job & j : jobs) {
                if (!layout_ok) {
                    break;   // the slots moved since these jobs were planned: no copies, dropped below
                }
                const layer & l = layers[j.il];
                group & g = groups[j.ig];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t esz = w->nb[2];
                    ggml_backend_tensor_set_async(as_backend, g.banks[ip], (const uint8_t *) w->data + (size_t) j.e*esz, (size_t) j.s*esz, esz);
                }
            }
            ggml_backend_synchronize(as_backend);
            lk_copy.unlock();
            t_as_copy_us += ggml_time_us() - t0;
            std::lock_guard<std::mutex> lock(mtx);
            for (const as_job & j : jobs) {
                moe_cache_lru & lru = groups[j.ig].lru;
                as_pend[j.ig][j.il*lru.n_expert + j.e] = 0;
                if (db_swap > 0) {
                    sw_spend[j.ig][j.s] = 0;
                }
                if (as_gen.load(std::memory_order_acquire) != gen) {   // lent, given or moved since it was planned
                    n_as_stale++;
                    continue;
                }
                // the slot may have been claimed again or the expert placed another way meanwhile: then drop the copy
                if (lru.key_of[j.s] != -1 || lru.slot_map[j.il][j.e] >= 0) {
                    n_as_stale++;
                    continue;
                }
                lru.key_of[j.s] = j.il*lru.n_expert + j.e;
                lru.slot_map[j.il][j.e] = j.s;
                lru.touch(j.s);
                n_as_published++;
            }
            jobs.clear();
        }
    }

    // LLAMA_MOE_ROUTE_TRACE=<path> (measurement): every decode lookup (<= 8 tokens) as int16 records [layer, n_ids, n_expert_used,
    // ids...] (token-major, best rank first per token), for cache rule simulations. LLAMA_MOE_ROUTE_TRACE_ALL=1: prompt batches too
    // (those that look up their experts: not the streamed layers of long prompts)
    static void route_trace(int32_t il, const std::vector<int32_t> & ids, int64_t n_used) {
        static FILE * rt = [] { const char * p = getenv("LLAMA_MOE_ROUTE_TRACE"); return p ? fopen(p, "wb") : nullptr; }();
        static const bool all = getenv("LLAMA_MOE_ROUTE_TRACE_ALL") && atoi(getenv("LLAMA_MOE_ROUTE_TRACE_ALL")) != 0;
        if (!rt || ids.size() > (size_t) (all ? 32767 : 8*n_used)) {
            return;
        }
        const int16_t h[3] = { (int16_t) il, (int16_t) ids.size(), (int16_t) n_used };
        fwrite(h, sizeof(h), 1, rt);
        for (int32_t e : ids) { const int16_t v = (int16_t) e; fwrite(&v, 2, 1, rt); }
        static int n_fl = 0;
        if (++n_fl % 4000 == 0) fflush(rt);
    }

    // a doorbell of layer il: the copy callback's work, with the ids (and x, w) read from the control block, then the answer
    void db_service(int32_t il) {
        std::lock_guard<std::mutex> lock(mtx);
        const int64_t t0 = ggml_time_us();
        std::atomic_thread_fence(std::memory_order_acquire);
        layer & l = layers[il];
        group & g = groups[l.ig];
        volatile ggml_moe_db * h = (volatile ggml_moe_db *) l.db->data;
        char * base = (char *) l.db->data;
        const int64_t n_tok  = h->n_tok;
        const int64_t n_used = h->n_used;
        const bool    hyb    = h->hyb && hybrid_layer_ok(il);
        const int32_t * h_ids = (const int32_t *) (base + h->ids_off);
        ids.assign(h_ids, h_ids + n_tok*n_used);
        route_trace(il, ids, n_used);

        if (hybrid_auto && !shadow && db_swap == 0) {
            gate_step(il, n_tok, hyb, t0);
        }
        if (db_swap > 0) {
            // a window is a pass of the main layers: the MTP layer of a shared draft cache (one call per draft token) only counts its
            // routing. As windows of their own, draft steps faded the counts 3 times a round: 30 swaps a round instead of 6 (2026-12-24)
            const bool main_l = il < n_main_layers;
            if (main_l && il <= sw_last_il) {
                // a new window: decay the counts, start a swap round on the admission thread
                sw_win++;
                if (n_tok > 1) {
                    sw_multi2 = sw_multi;
                    sw_multi  = sw_win;
                }
                // LLAMA_MOE_DB_SWAP_EVERY=N: a round every N windows (fewer copies sharing the host memory with the CPU experts)
                static const int64_t every = getenv("LLAMA_MOE_DB_SWAP_EVERY") ? std::max(1, atoi(getenv("LLAMA_MOE_DB_SWAP_EVERY"))) : 1;
                if (sw_win % every == 0) {
                    sw_round.store(true, std::memory_order_release);
                }
                as_cv.notify_one();
            }
            if (main_l) {
                sw_last_il = il;
            }
            std::vector<float> & cnt = sw_cnt[l.ig];
            for (int32_t e : ids) {
                cnt[(size_t) il*g.lru.n_expert + e] += 1.0f;
            }
        }
        if (hyb) {
            const float * h_x = (const float *) (base + h->x_off);
            const float * h_w = (const float *) (base + h->w_off);
            l.x.assign(h_x, h_x + n_tok*n_embd);
            l.w.assign(h_w, h_w + n_tok*n_used);
            volatile uint32_t * f = (volatile uint32_t *) l.flag->data;
            const double wait_us = f[2]/1000.0;
            t_flag_wait_us += wait_us;
            n_flag_waits++;
            if (hybrid_auto) {
                share_update(wait_us, wait_us < 2.0 ? 10.0 : 0.0);
            }
            f[2] = 0;
            n_flag_timeouts = std::max<size_t>(n_flag_timeouts, f[3]);
            flag_timeouts_check(il);
        }

        // device plan: the device chose the slots (in the answer area); the misses (the zero slot) are the CPU's, exactly as
        // the device decided; no planning, no uploads; the device did not wait for this answer
        if (db_devplan && h->dp_on && h->hyb) {
            const int32_t * gs = (const int32_t *) (base + h->ans_off);
            const int32_t zero = g.n_slots;
            l.cpu_experts.clear();
            size_t n_hit_dp = 0, n_split = 0;
            // the CPU worker picks its (token, expert) pairs by map_dev[e] == zero: it must be the device's choice
            std::fill(l.map_dev.begin(), l.map_dev.end(), -1);
            for (size_t i = 0; i < ids.size(); ++i) {
                l.map_dev[ids[i]] = gs[i];
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                if (gs[i] == zero) {
                    if (std::find(l.cpu_experts.begin(), l.cpu_experts.end(), ids[i]) == l.cpu_experts.end()) {
                        l.cpu_experts.push_back(ids[i]);
                    }
                } else if (gs[i] > zero) {
                    // a spare slot: a miss the device copied in itself, for this layer only
                    n_split = std::max<size_t>(n_split, (size_t) (gs[i] - zero));
                } else {
                    n_hit_dp++;
                    if (db_swap > 0 && gs[i] >= 0 && gs[i] < zero) {
                        sw_used[l.ig][gs[i]] = sw_win;
                    }
                }
            }
            if (!hybrid_layer_ok(il) && !l.cpu_experts.empty()) {
                GGML_ABORT("doorbell device plan: layer %d has misses but no CPU path", il);
            }
            l.ids = ids;
            wait_cpu();
            l.pf_job = false;
            l.t_start = ggml_time_us();
            job_done.store(false, std::memory_order_relaxed);
            job_layer.store(il, std::memory_order_release);
            n_cpu_experts += l.cpu_experts.size();
            t_db_gpu_wait_us += h->wait_ns/1000.0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            h->ack = h->req;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            stats_small.hits   += n_hit_dp;
            stats_small.misses += l.cpu_experts.size() + n_split;
            n_db_split += n_split;
            if (db_split > 0) {
                static const char * fx = getenv("LLAMA_MOE_DB_SPLIT_SHARE");
                static const float  fv = fx ? (float) atof(fx) : -1.0f;
                h->sp_share = fv >= 0.0f ? fv : (float) cur_share();
            }
            n_db_calls++;
            n_dp_calls++;
            n_hybrid_calls++;
            t_db_us += ggml_time_us() - t0;
            t_upload_us += ggml_time_us() - t0;
            return;
        }

        size_t n_hit = 0;
        if (hyb) {
            g.lru.plan_hybrid(il, ids.data(), ids.size(), db_async > 0 || db_swap > 0 ? 0.0 : cur_share(), fills, l.cpu_experts, n_hit, n_expert_used, tail_rank, &tail_skipped);
            n_tail_skip += tail_skipped.size();
        } else if (const std::vector<int32_t> & pk = kept_ids(il, ids); !g.lru.plan(il, pk.data(), pk.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        // late pass (the graph joins: the backend set n_fill = K): the late uploads are listed after the early ones and the
        // device copies them on a second stream while the first pass runs (it reads the zero slot for them)
        uint32_t * h_nfill = (uint32_t *) (base + h->ans_off + h->slots_cap*sizeof(int32_t));
        ggml_moe_db_fill * h_fill = (ggml_moe_db_fill *) (h_nfill + 2);
        uint32_t * h_nlate = (uint32_t *) (h_fill + h->max_fill);
        const bool late_on = late_k > 0 && hyb && h->n_fill == (uint32_t) late_k && l.late_graph && n_tok <= 8;
        fills_late.clear();
        if (late_k > 0 && h->n_fill == (uint32_t) late_k) {
            int32_t * h_ls = (int32_t *) ((ggml_moe_db_fill *) (h_nlate + 2) + h->max_fill);
            if (late_on) {
                late_split(l, g, h_ls, nullptr, h_ls + db_max_tok*late_k);
            } else {
                // the graph's late pass still runs: zero slots, nothing to upload
                std::fill(h_ls, h_ls + n_tok*late_k, g.n_slots);
                std::fill(h_ls + db_max_tok*late_k, h_ls + db_max_tok*late_k + n_tok*late_k, 0);
                h_nlate[0] = 0;
            }
        }

        int32_t * h_slots = (int32_t *) (base + h->ans_off);
        const int32_t * map = (const int32_t *) l.slot_map->data;
        const int64_t n_expert = l.slot_map->ne[1];
        if (hyb) {
            // the experts computed by the CPU read the zero slot on the device, so they add nothing there
            std::copy(map, map + n_expert, l.map_dev.begin());
            for (int32_t e : l.cpu_experts) {
                l.map_dev[e] = g.n_slots;
            }
            for (int32_t e : tail_skipped) {
                l.map_dev[e] = g.n_slots;
            }
            for (const auto & f : fills_late) {
                l.map_dev[f.expert] = g.n_slots;
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                h_slots[i] = l.map_dev[ids[i]];
                if (db_swap > 0 && h_slots[i] < g.n_slots) {
                    sw_used[l.ig][h_slots[i]] = sw_win;
                }
            }
            l.ids = ids;
            wait_cpu();
            if (preread && h->pad[1] != 0) {
                db_preread(il, l, g, (const int32_t *) (base + h->pad[1]));
            }
            l.pf_job = false;
            l.t_start = ggml_time_us();
            job_done.store(false, std::memory_order_relaxed);
            job_layer.store(il, std::memory_order_release);
            n_cpu_experts += l.cpu_experts.size();
        } else {
            for (size_t i = 0; i < ids.size(); ++i) {
                h_slots[i] = map[ids[i]];
            }
        }

        // the uploads, consecutive experts going to consecutive slots in one piece
        size_t bytes = 0;
        if (ce_backend != nullptr && !fills.empty()) {
            const int64_t tc = ggml_time_us();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t esz = w->nb[2];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    ggml_backend_tensor_set_async(ce_backend, bank, (const uint8_t *) w->data + fills[i].expert*esz, (size_t) fills[i].slot*esz, n*esz);
                    bytes += n*esz;
                    i += n;
                }
            }
            ggml_backend_synchronize(ce_backend);
            t_ce_us += ggml_time_us() - tc;
            ce_bytes += bytes;
            n_ce_calls++;
            h_nfill[0] = 0;
        } else {
            h_nfill[0] = (uint32_t) db_fill_list(l, g, fills, h_fill, bytes);
        }
        if (late_on) {
            h_nlate[0] = (uint32_t) db_fill_list(l, g, fills_late, (ggml_moe_db_fill *) (h_nlate + 2), bytes);
        }

        t_db_gpu_wait_us += h->wait_ns/1000.0;
        n_db_timeouts = std::max<size_t>(n_db_timeouts, h->timeouts);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        h->ack = h->req;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        stats & st = stats_small;
        st.hits   += n_hit;
        st.misses += fills.size() + fills_late.size() + (hyb ? l.cpu_experts.size() : 0);
        st.bytes  += bytes;
        if (db_async > 0 && hyb && !l.cpu_experts.empty()) {
            as_claim(il, l, g);
        }
        n_db_calls++;
        t_db_us += ggml_time_us() - t0;
        if (hyb) {
            n_hybrid_calls++;
            t_upload_us += ggml_time_us() - t0;
        }
    }

    // doorbell pre-read (LLAMA_MOE_PREREAD=1 with LLAMA_MOE_DOORBELL=1): the predictions for layer il + 1 came with layer il's ids
    // (pred: k, n, then n ids, each token's k best first). The experts of each token's best pr_top ranks that are not in VRAM
    // (in rank order over the tokens, no repeats, at most pr_cap) are read by the CPU pool after this layer's job, until a new
    // job is posted. Called with the CPU job done (no pre-read running then); also counts how many of the previous
    // predictions for il this layer's CPU experts used. Lossless (only reads).
    void db_preread(int32_t il, const layer & l, const group & g, const int32_t * pred) {
        std::vector<int32_t> & was = pr_pred_of[il];
        for (int32_t e : l.cpu_experts) {
            n_pr_used += std::find(was.begin(), was.end(), e) != was.end();
        }
        n_pr_cpu += l.cpu_experts.size();
        was.clear();
        pr_stop.store(true, std::memory_order_release);
        LC_SPIN_WHILE(pr_running.load(std::memory_order_acquire));
        pr_stop.store(false, std::memory_order_relaxed);
        pr_chunks.clear();
        const int32_t k = pred[0], n = pred[1];
        const int32_t tl = il + 1;
        if (n <= 0 || k <= 0 || tl >= (int32_t) layers.size() || layers[tl].ig != l.ig) {
            pr_ready.store(false, std::memory_order_relaxed);
            return;
        }
        std::vector<int32_t> & sel = pr_pred_of[tl];
        sel.clear();
        const int32_t * sm = g.lru.slot_map[tl];
        const int32_t nt = n/k;
        for (int32_t r = 0; r < std::min(k, pr_top) && (int) sel.size() < pr_cap; ++r) {
            for (int32_t t = 0; t < nt && (int) sel.size() < pr_cap; ++t) {
                const int32_t e = pred[2 + t*k + r];
                if (e < 0 || e >= g.lru.n_expert || sm[e] >= 0 || std::find(sel.begin(), sel.end(), e) != sel.end()) continue;
                sel.push_back(e);
            }
        }
        const layer & ln = layers[tl];
        for (int32_t e : sel) {
            for (const ggml_tensor * w : ln.experts) {
                const uint8_t * p = (const uint8_t *) w->data + e*w->nb[2];
                for (size_t o = 0; o < w->nb[2]; o += pr_chunk) {
                    pr_chunks.push_back({ p + o, std::min<size_t>(pr_chunk, w->nb[2] - o) });
                }
            }
        }
        n_pr_experts += sel.size();
        pr_ready.store(!pr_chunks.empty(), std::memory_order_relaxed);
    }

    // doorbell: the upload list of fills (consecutive experts going to consecutive slots in one piece), returns its length
    int64_t db_fill_list(const layer & l, const group & g, const std::vector<moe_cache_lru::fill> & fl, ggml_moe_db_fill * out, size_t & bytes) const {
        int64_t n_fill = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            ggml_tensor * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fl.size();) {
                size_t n = 1;
                while (i + n < fl.size() && fl[i + n].expert == fl[i].expert + (int32_t) n && fl[i + n].slot == fl[i].slot + (int32_t) n) {
                    n++;
                }
                GGML_ASSERT(n_fill < db_max_fill);
                out[n_fill].src = (uint64_t) (uintptr_t) ((const uint8_t *) w->data + fl[i].expert*expert_size);
                out[n_fill].dst = (uint64_t) (uintptr_t) ((uint8_t *) bank->data + fl[i].slot*expert_size);
                out[n_fill].n   = n*expert_size;
                n_fill++;
                bytes += n*expert_size;
                i += n;
            }
        }
        return n_fill;
    }

    // late pass: moves the uploads in fills to fills_late unless a token would need more than late_k late slots (those stay
    // early), and writes the late slots and router weights of each token (zero slot padding) into the layer's pinned copies
    void late_split(layer & lh, group & g, int32_t * ps, float * pw, int32_t * pr = nullptr) {
        const int64_t n_tok = (int64_t) ids.size()/n_expert_used;
        late_slot.assign(g.lru.n_expert, -1);
        for (const auto & f : fills) {
            late_slot[f.expert] = f.slot;
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            int c = 0;
            for (int64_t r = 0; r < n_expert_used; ++r) {
                const int32_t e = ids[t*n_expert_used + r];
                if (late_slot[e] >= 0) {
                    if (c < late_k) {
                        c++;
                    } else {
                        late_slot[e] = -1; // early for every token
                        n_late_early++;
                    }
                }
            }
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            int c = 0;
            for (int64_t r = 0; r < n_expert_used; ++r) {
                const int32_t e = ids[t*n_expert_used + r];
                if (late_slot[e] >= 0) {
                    ps[t*late_k + c] = late_slot[e];
                    if (pr) {
                        pr[t*late_k + c] = (int32_t) r;
                    } else {
                        pw[t*late_k + c] = lh.w[t*n_expert_used + r];
                    }
                    c++;
                }
            }
            for (; c < late_k; ++c) {
                ps[t*late_k + c] = g.n_slots;
                if (pr) {
                    pr[t*late_k + c] = 0;
                } else {
                    pw[t*late_k + c] = 0.0f;
                }
            }
        }
        std::vector<moe_cache_lru::fill> early;
        for (const auto & f : fills) {
            (late_slot[f.expert] >= 0 ? fills_late : early).push_back(f);
        }
        fills.swap(early);
        n_late += fills_late.size();
        n_late_calls++;
    }

    // late pass: the late uploads on the second stream, then a new value of the layer's flag the barrier waits for, written
    // after them on the same stream
    size_t late_copy(int32_t il, layer & lh, group & g) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < lh.experts.size(); ++ip) {
            const ggml_tensor * w    = lh.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (const auto & f : fills_late) {
                const uint8_t * p = arena ? arena->get_ready(il, (int32_t) ip, f.expert) : nullptr;
                ggml_backend_tensor_set_async(lt_backend, bank, p ? p : (const uint8_t *) w->data + f.expert*expert_size, f.slot*expert_size, expert_size);
                bytes += expert_size;
            }
        }
        int32_t * ring = (int32_t *) lt_ring->data;
        const uint32_t ri = lt_ring_i++ % 256;
        ring[ri] = (int32_t) ++lh.l_seq;
        ggml_backend_tensor_set_async(lt_backend, lh.l_flag, &ring[ri], 0, sizeof(int32_t));
        return bytes;
    }

    // flag mode: write the CPU's output where the GPU reads it, then release the GPU's wait
    void post_cpu_out(layer & l) {
        memcpy(l.cpu_out->data, l.out.data(), l.out.size()*sizeof(float));
        std::atomic_thread_fence(std::memory_order_release);
        volatile uint32_t * f = (volatile uint32_t *) l.flag->data;
        f[0] = f[0] + 1;
    }

    // the GPU reads only the rows of the CPU's pairs (marked behind the flag): the others are neither cleared nor sent
    bool pf_rows() const { return n_embd % 256 == 0 && pf_max <= 2048; }

    void post_pf_out(layer & l) {
        // compute_cpu wrote pf_out in place
        std::atomic_thread_fence(std::memory_order_release);
        volatile uint32_t * f = (volatile uint32_t *) l.pf_flag->data;
        f[0] = f[0] + 1;
    }

    // lookahead: the router (and selection bias) of layer il+1, to be applied to layer il's expert input in the graph
    ggml_tensor * lookahead_router(int32_t il, ggml_tensor ** bias, int * k) const {
        if (!la_pred_on || il < 0 || il + 1 >= (int32_t) layers.size() || layers[il].ig < 0 || la_gi[il + 1] == nullptr ||
                layers[il + 1].ig != layers[il].ig) {
            return nullptr;
        }
        *bias = la_bi[il + 1];
        *k    = la_k;
        return la_gi[il + 1];
    }

    void set_lookahead_layer(int32_t il, ggml_tensor * pred) {
        if (il >= 0 && il < (int32_t) layers.size()) {
            layers[il].la_pred = pred;
        }
    }

    bool prefill_enabled(int64_t n_tokens) const {
        return pf && n_tokens > max_batch && n_tokens <= pf_max;
    }

    // a large-batch graph registers (or with x nullptr clears) the tensors of the prefill share of layer il
    ggml_tensor * set_prefill_layer(int32_t il, ggml_tensor * x, ggml_tensor * w, const ggml_tensor * ids, llama_moe_cache::act_type act, float limit, ggml_tensor * pred) {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        layer & l = layers[il];
        l.p_pred = pred;
        if (!pf || x == nullptr || !hybrid_layer_ok(il) || act == llama_moe_cache::ACT_NONE || !cpu_can(l, act) || x->ne[1] > pf_max) {
            l.p_x = nullptr;
            return nullptr;
        }
        l.p_x   = x;
        l.p_w   = w;
        l.p_ids = ids;
        l.act   = act;
        l.limit = limit;
        return pf_out;
    }

    ggml_tensor * prefill_add(ggml_context * ctx, int32_t il, ggml_tensor * moe_out) {
        const layer & l = layers[il];
        if (!ggml_is_contiguous(moe_out)) {
            moe_out = ggml_cont(ctx, moe_out);
        }
        ggml_tensor * res = pf_rows() ? ggml_host_add_rows(ctx, moe_out, (const float *) pf_out->data, (uint32_t *) l.pf_flag->data) :
            ggml_host_add(ctx, moe_out, (const float *) pf_out->data, (uint32_t *) l.pf_flag->data);
        res->src[1] = l.p_x;   // not read there: its memory is not reused before the CPU has its copy (prefill_read)
        return res;
    }

    // the router of layer il + 1, to be applied to layer il's expert input (a guess of the experts layer il + 1 uses), or nullptr
    ggml_tensor * next_router(int32_t il) const {
        return il >= 0 && il + 1 < std::min((int32_t) pf_gi.size(), n_main_layers) ? pf_gi[il + 1] : nullptr;
    }

    // the read back of the prefill share's inputs of w's layer. First (rest = false) the router weights, before the caller's sync for the ids;
    // after that sync (rest = true) the expert input, 8 KB per token, on a stream of its own: the job waits for it (compute_cpu),
    // the GPU goes on. The graph keeps x until the job's output is added (prefill_add)
    void prefill_read(ggml_backend_t backend, const ggml_tensor * w, bool rest) {
        if (!rest) {
            pf_read_il = -1;
        }
        const auto it = bindings.find(w);
        if (!pf || it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        const layer & l = layers[il];
        if (l.p_x == nullptr || ggml_nbytes(l.p_x) > ggml_nbytes(pf_x) || ggml_nbytes(l.p_w) > ggml_nbytes(pf_w)) {
            return;
        }
        if (!pf_be) {
            pf_be.reset(ggml_backend_dev_init(ggml_backend_get_device(backend), nullptr));
            if (!pf_be) {
                return;
            }
        }
        if (!rest) {
            wait_cpu();   // the previous layer's job reads pf_x
            ggml_backend_tensor_get_async(backend, l.p_w, pf_w->data, 0, ggml_nbytes(l.p_w));
        } else {
            ggml_backend_tensor_get_async(pf_be.get(), l.p_x, pf_x->data, 0, ggml_nbytes(l.p_x));
            pf_read_il = il;
        }
    }

    // where each expert of w is: src its device address if the cache holds it, else its host address; dev[e] = 1 on the device
    void expert_sources(ggml_backend_t backend, const ggml_tensor * w, std::vector<const uint8_t *> & src, std::vector<uint8_t> & dev) {
        hot_busy_us.store(ggml_time_us(), std::memory_order_relaxed);
        if (la_backend) {
            la_wait_idle();
            std::lock_guard<std::mutex> lock(mtx);
            la_join(backend);
        }
        const int64_t n_expert = w->ne[2];
        src.resize(n_expert);
        dev.assign(n_expert, 0);
        const int32_t * slots = nullptr;
        const uint8_t * bank  = nullptr;
        const auto it = bindings.find(w);
        if (it != bindings.end()) {
            const group & g = groups[layers[it->second.il].ig];
            if (backend == devices[g.id].backend) {
                slots = g.lru.slot_map[it->second.il];
                bank  = (const uint8_t *) g.banks[it->second.ip]->data;
            }
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            if (slots != nullptr && slots[e] >= 0) {
                src[e] = bank + (size_t) slots[e]*w->nb[2];
                dev[e] = 1;
                continue;
            }
            const uint8_t * p = arena_expert(w, e);
            src[e] = p ? p : (const uint8_t *) w->data + e*w->nb[2];
        }
    }

    // large-batch copy callback, once per ubatch and layer with the selected experts ids_data (as read, ids' strides) and the
    // experts to upload: picks the CPU's experts, takes them out of used, points their pairs on the device elsewhere, starts the job
    bool prefill_plan(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * ids_t, std::vector<int32_t> & ids_data, std::vector<bool> & used, const std::vector<uint8_t> * staged) {
        if (!pf) {
            return false;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return false;
        }
        const int32_t il = it->second.il;
        layer & l = layers[il];
        const bool was_read = pf_read_il == il;
        pf_read_il = -1;
        if (l.p_x == nullptr) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mtx);
        stats_tick();
        const int64_t t0 = ggml_time_us();
        const int64_t n_used = ids_t->ne[0], n_tok = ids_t->ne[1];
        const int64_t n_expert = (int64_t) used.size();

        // the previous layer of this ubatch: its CPU and GPU times (the backend was synchronized before this callback). Not at the MTP
        // layer of a shared draft cache: another context's pass, so the span since the target's last layer is no layer's time (it
        // read as 1.3 ms per upload, and short follow-up prompts went to the CPU: 0.8 s instead of 0.3, PCIe 4.0 x4, 2026-12-25)
        if (pf_prev_il >= 0 && pf_prev_il < il && il < n_main_layers && pf_fixed < 0.0) {
            const layer & lp = layers[pf_prev_il];
            const double wait_us = ((volatile uint32_t *) lp.pf_flag->data)[2]/1000.0;
            const double c = (double) lp.t_job/pf_prev_ncpu;
            // store mode: this layer's arena reads (before this call) are not the GPU's time
            const double g = std::max(0.0, (double) (t0 - pf_prev_t0) - wait_us - (double) pf_arena_us)/std::max<int64_t>(pf_prev_ngpu, 1);
            constexpr double a = 0.25;
            pf_c_us = pf_measured ? pf_c_us + a*(c - pf_c_us) : c;
            pf_g_us = pf_measured ? pf_g_us + a*(g - pf_g_us) : g;
            pf_measured = true;
            t_pf_wait_us += wait_us;
            // uploads that overlap the compute have no cost per expert to balance. The layer's copies ahead still running when it needs them:
            // the link is what the prompt waits for, more for the CPU. Else as many experts as the CPU gets done before the GPU needs them
            pf_share_used = std::clamp(pf_share_used + (pf_link_busy ? 0.03 : wait_us > 100.0 ? -0.03 : wait_us < 20.0 ? 0.02 : 0.0), 0.02, 0.95);
        }
        pf_prev_il = -1;

        auto post_zero = [&]() {
            // the graph adds pf_out after the layer's experts in any case
            if (pf_rows()) {
                memset((uint32_t *) l.pf_flag->data + 4, 0, n_tok*sizeof(uint32_t));
            } else {
                memset(pf_out->data, 0, n_tok*n_embd*sizeof(float));
            }
            std::atomic_thread_fence(std::memory_order_release);
            volatile uint32_t * f = (volatile uint32_t *) l.pf_flag->data;
            f[0] = f[0] + 1;
        };
        if (l.p_ids != ids_t || l.p_x->ne[1] != n_tok || ggml_nelements(l.p_w) != n_used*n_tok) {
            if (n_pf_mismatch++ == 0) {
                LLAMA_LOG_WARN("llama_moe_cache: prefill share: layer %d's registered tensors do not match the graph, no CPU share\n", il);
            }
            wait_cpu();
            post_zero();
            return true;
        }
        wait_cpu();

        // the selected experts in token order
        l.ids.resize(n_tok*n_used);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                l.ids[t*n_used + k] = ids_data[t*ids_t->nb[1]/sizeof(int32_t) + k*ids_t->nb[0]/sizeof(int32_t)];
            }
        }
        route_trace(il, l.ids, n_used);
        pf_cnt.assign(n_expert, 0);
        for (int32_t e : l.ids) {
            pf_cnt[e]++;
        }
        // the candidates: experts that would be uploaded (not in the cache), used by at most pf_maxt tokens, fewest first
        const group & g = groups[l.ig];
        const int32_t * slots = g.lru.slot_map[il];
        std::vector<std::pair<int32_t, int32_t>> cand;
        int64_t n_stream = 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (pf_cnt[e] == 0 || (slots != nullptr && slots[e] >= 0)) {
                continue;
            }
            n_stream++;
            if (staged != nullptr && (*staged)[e]) {
                continue;
            }
            if (pf_cnt[e] <= (staged != nullptr ? pf_maxt_used : pf_maxt)) {
                cand.emplace_back(pf_cnt[e], e);
            }
        }
        std::sort(cand.begin(), cand.end());
        // the fault threads read the layer's missed experts (the GPU's copies and the CPU's) in parallel while the copy and
        // the CPU job fault on them: the copy alone reads the mapping at queue depth ~1 (pcbox1 DS4.1: 1.9 GB/s vs 5.7 the
        // drive does). LLAMA_MOE_PREFILL_TOUCH=0: off
        if (pf_touch && arena && arena->touch_only && arena->no_wait) {
            if (fault_auto) {
                fault_check();
            }
            if (!fault_auto || fault_on) {
                std::vector<std::pair<int32_t, std::vector<int32_t>>> lst(1);
                lst[0].first = il;
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (pf_cnt[e] > 0 && (slots == nullptr || slots[e] < 0)) {
                        lst[0].second.push_back(e);
                    }
                }
                arena->touch_bulk(lst);
                n_pf_touch += lst[0].second.size();
            }
        }
        const double share = pf_fixed >= 0.0 ? pf_fixed : staged != nullptr ? pf_share_used : std::clamp(pf_g_us/(pf_c_us + pf_g_us), 0.05, 0.9);
        // the CPU's pairs are pointed at experts the GPU computes and their tokens do not use: keep enough of them
        int64_t n_used_e = 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            n_used_e += pf_cnt[e] > 0;
        }
        const int64_t take = std::max<int64_t>(0, std::min<int64_t>({ (int64_t) cand.size(), std::llround(share*n_stream), n_used_e - 2*n_used }));
        n_pf_layers++;
        n_pf_stream += n_stream;
        if (take == 0) {
            post_zero();
            t_pf_plan_us += ggml_time_us() - t0;
            return true;
        }

        if (!was_read) {
            ggml_backend_tensor_get_async(backend, l.p_x, pf_x->data, 0, ggml_nbytes(l.p_x));
            ggml_backend_tensor_get_async(backend, l.p_w, pf_w->data, 0, ggml_nbytes(l.p_w));
        }

        pf_on_cpu.assign(n_expert, 0);
        l.cpu_experts.clear();
        const int32_t zero = g.n_slots;
        std::fill(l.map_dev.begin(), l.map_dev.end(), -1);
        for (int64_t i = 0; i < take; ++i) {
            const int32_t e = cand[i].second;
            pf_on_cpu[e] = 1;
            used[e] = false;
            l.cpu_experts.push_back(e);
            l.map_dev[e] = zero;
        }
        // the experts the GPU computes, most used first: the CPU's pairs are pointed at the first one their token does not use
        std::vector<std::pair<int32_t, int32_t>> top;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (pf_cnt[e] > 0 && !pf_on_cpu[e]) {
                top.emplace_back(-pf_cnt[e], e);
            }
        }
        std::sort(top.begin(), top.end());
        GGML_ASSERT((int64_t) top.size() >= 2*n_used && "prefill share: too few experts left on the GPU");
        if (!was_read) {
            ggml_backend_synchronize(backend);
        }
        wb_sync();
        l.pf_x_wait = was_read;
        l.pf_ntok = n_tok;   // the job reads pf_x in place: the next layer's read back waits for the job (wait_cpu)
        l.w.assign((const float *) pf_w->data, (const float *) pf_w->data + n_tok*n_used);
        float * wd = (float *) pf_w->data;
        size_t n_pairs = 0;
        uint32_t * mask = (uint32_t *) l.pf_flag->data + 4;   // the rows the CPU adds to (ggml_host_add_rows)
        std::vector<int32_t> row(n_used);
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * te = l.ids.data() + t*n_used;
            std::copy(te, te + n_used, row.begin());
            mask[t] = 0;
            for (int64_t k = 0; k < n_used; ++k) {
                if (!pf_on_cpu[te[k]]) {
                    continue;
                }
                mask[t] = 1;
                // not used by the token, nor taken by one of its earlier CPU pairs
                int32_t r = -1;
                for (const auto & p : top) {
                    if (std::find(row.begin(), row.end(), p.second) == row.end()) {
                        r = p.second;
                        break;
                    }
                }
                GGML_ASSERT(r >= 0);
                row[k] = r;
                ids_data[t*ids_t->nb[1]/sizeof(int32_t) + k*ids_t->nb[0]/sizeof(int32_t)] = r;
                wd[t*n_used + k] = 0.0f;
                n_pairs++;
            }
        }
        // the job: the worker reads l.ids, pf_x, l.w, l.cpu_experts and l.map_dev
        l.pf_job  = true;
        l.t_start = ggml_time_us();
        job_done.store(false, std::memory_order_relaxed);
        job_layer.store(il, std::memory_order_release);

        ggml_backend_tensor_set_async(backend, const_cast<ggml_tensor *>(ids_t), ids_data.data(), 0, ggml_nbytes(ids_t));
        ggml_backend_tensor_set_async(backend, l.p_w, pf_w->data, 0, ggml_nbytes(l.p_w));
        // the ids are pageable: that copy returned once staged, and pf_w is not written again before the next layer's sync
        static const bool dbg = getenv("LLAMA_MOE_PREFILL_DEBUG") != nullptr;
        if (dbg) {
            std::vector<int32_t> chk(ids_data.size());
            ggml_backend_tensor_get(ids_t, chk.data(), 0, ggml_nbytes(ids_t));
            int bad = 0, dup = 0;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t k = 0; k < n_used; ++k) {
                    const int32_t e = chk[t*ids_t->nb[1]/4 + k*ids_t->nb[0]/4];
                    bad += e < 0 || e >= n_expert;
                    for (int64_t j = 0; j < k; ++j) {
                        dup += chk[t*ids_t->nb[1]/4 + j*ids_t->nb[0]/4] == e;
                    }
                }
            }
            LLAMA_LOG_INFO("pf dbg: layer %d n_tok %d n_used %d nb %zu %zu nbytes %zu (data %zu) stream %d take %d pairs %zu bad %d dup %d same %d w %s\n",
                il, (int) n_tok, (int) n_used, ids_t->nb[0], ids_t->nb[1], ggml_nbytes(ids_t), ids_data.size()*4, (int) n_stream, (int) take, n_pairs, bad, dup,
                (int) (chk == ids_data), ggml_get_name(l.p_w));
        }

        pf_prev_il   = il;
        pf_prev_t0   = l.t_start;
        pf_prev_ncpu = take;
        pf_prev_ngpu = n_stream - take;
        n_pf_cpu    += take;
        n_pf_pairs  += n_pairs;
        t_pf_plan_us += ggml_time_us() - t0;
        return true;
    }

    ggml_tensor * hybrid_add(ggml_context * ctx, int32_t il, ggml_tensor * moe_out) {
        const layer & l = layers[il];
        if (flag_mode) {
            if (!ggml_is_contiguous(moe_out)) {
                moe_out = ggml_cont(ctx, moe_out);
            }
            return ggml_host_add(ctx, moe_out, (const float *) l.cpu_out->data, (uint32_t *) l.flag->data);
        }
        ggml_tensor * cpu_out = ggml_view_2d(ctx, l.cpu_out, moe_out->ne[0], moe_out->ne[1], l.cpu_out->nb[1], 0);
        return ggml_add(ctx, moe_out, cpu_out);
    }

    // on for Qwen4 on Windows with its experts in a file mapping that the RAM cannot hold (3060 Ti, 16 GB of RAM, 2 runs each: no drafts
    // 12.0 -> 17.0 tok/s, with drafts the same; Linux has store mode, and without it no gain)
    bool willneed_default() const {
#ifdef _WIN32
        size_t n = 0;
        const ggml_tensor * first = nullptr;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : l.experts) {
                n += ggml_nbytes(t);
                first = first ? first : t;
            }
        }
        int f; uint64_t o;
        return arch_q4 && first && n + ((size_t) 2 << 30) > llama_moe_ram_limit() && llama_mapped_reader().find(first->data, ggml_nbytes(first), f, o);
#else
        return false;
#endif
    }

    // LLAMA_MOE_WILLNEED: ask the kernel to read the missed experts' pages now, all of them at once
    void willneed_experts(const std::vector<ggml_tensor *> & experts, const std::vector<moe_cache_lru::fill> & fills, const std::vector<int32_t> & cpu) {
#if defined(__linux__) || defined(_WIN32)
        const int64_t t0 = ggml_time_us();
        llama_memory_ranges mr;
        auto one = [&](int32_t e) {
            for (const ggml_tensor * w : experts) {
                mr.push_back({ (const char *) w->data + (size_t) e*w->nb[2], w->nb[2] });
                n_wn_ranges++;
            }
        };
        for (int32_t e : cpu) {
            one(e);
        }
        for (const moe_cache_lru::fill & f : fills) {
            one(f.expert);
        }
        llama_prefetch(std::move(mr));   // MADV_WILLNEED / PrefetchVirtualMemory
        n_wn_calls++;
        t_wn_us += ggml_time_us() - t0;
#else
        GGML_UNUSED(experts); GGML_UNUSED(fills); GGML_UNUSED(cpu);
#endif
    }

    // auto share: the CPU was late by wait us (the GPU or host waited for it), or done early by idle us, per layer call
    void share_update(double wait_us, double idle_us) {
        ctl_wait_us += wait_us;
        ctl_idle_us += idle_us;
        if (++ctl_calls < ctl_window) {
            return;
        }
        const double wait = ctl_wait_us/ctl_calls, idle = ctl_idle_us/ctl_calls;
        const double old = hybrid_share;
        if (share_rule && link_gbs > 0.0) {
            const double dt = t_cpu_us - rule_t_cpu;
            const size_t dn = n_cpu_experts - rule_n_cpu;
            rule_t_cpu = t_cpu_us;
            rule_n_cpu = n_cpu_experts;
            ctl_wait_us = ctl_idle_us = 0.0;
            ctl_calls = 0;
            if (dn < 64 || dt <= 0.0 || tune_active) { // a tuner trial: the arms change the CPU's load; hold the share and the rate
                return;
            }
            const double R_win = expert_bytes*dn/dt/1e3; // GB/s
            rule_R_ema = rule_R_ema > 0.0 ? 0.7*rule_R_ema + 0.3*R_win : R_win;
            const double R = rule_R_ema;
            const double target = std::clamp(std::round(link_gbs/(link_gbs + rule_k*R)*20.0)/20.0, 0.10, share_max);
            // a step at a time toward the target
            hybrid_share = target > hybrid_share + 0.025 ? hybrid_share + 0.05 : target < hybrid_share - 0.025 ? hybrid_share - 0.05 : hybrid_share;
            if (hybrid_share != old) {
                n_share_changes++;
                LLAMA_LOG_DEBUG("llama_moe_cache: hybrid share %.2f -> %.2f (rule: link %.1f GB/s, CPU %.1f GB/s)\n", old, hybrid_share, link_gbs, R);
            }
            rule_R_last = R;
            // fetch rule margin from cost vs gain (2026-12-13): R / link = upload time / CPU time for the same expert. Cheap
            // uploads (ratio < 1.5): margin 0, decay 0.7 (Qwen4 8 GB pcbox ratio 1.1-1.35: margin 0 106.3 vs margin 1-2
            // 100.3-102.1 tok/s; Qwen3.8 pcbox1 0.65-0.7: margins within 1%). Expensive (DS4.1 pcbox1 unpinned, 2.0): margin
            // 1.2 x ratio (whole steps, at least 2), decay 0.85: margin 3 27.16 vs margin 0 24.12, LRU 25.07. Hysteresis 1.4 / 1.6.
            // LLAMA_MOE_FR (user parameters) turns it off
            {
                // the ratio only ratchets up: the CPU rate is low while the cache is cold and moves with the load the margin
                // itself creates (v2 flipped 2 <-> 3, once back to 0: DS4.1 pcbox1 25.8 tok/s, 202 GB uploaded)
                // from a slower average of the CPU rate (0.9 / 0.1 per update): one high reading took v3 from 3 to 4
                fr_R_slow = fr_R_slow > 0.0 ? 0.9*fr_R_slow + 0.1*R_win : R_win;
                const double ratio = std::max(fr_auto_ratio, fr_R_slow/link_gbs);
                const bool on = ratio >= 1.6;
                // whole steps of 1.2 x ratio: 1.5 x ratio in 0.5 steps went 2.5 -> 4.0 as the CPU rate rose (ratio 1.7 -> 2.6)
                // and gave 26.3 vs 27.1 tok/s for a fixed margin 3 (DS4.1 pcbox1, uploads 151-156 vs 95-126 GB)
                const float mg = on ? (float) std::max(2.0, std::round(1.2*ratio)) : 0.0f;
                if (mg != fr_auto_mg) {
                    bool any = false;
                    for (auto & gr : groups) {
                        if (gr.lru.fr_on && !gr.lru.fr_user) {
                            gr.lru.fr_mg = mg;
                            gr.lru.fr_d  = mg > 0.0f ? 0.85f : 0.7f;
                            any = true;
                        }
                    }
                    if (any && n_fr_auto++ < 8) {
                        LLAMA_LOG_INFO("llama_moe_cache: fetch rule margin %.1f, decay %.2f (upload / CPU cost %.2f: CPU %.1f GB/s, link %.1f GB/s)\n",
                            mg, mg > 0.0f ? 0.85 : 0.7, ratio, fr_R_slow, link_gbs);
                    }
                    fr_auto_mg = mg;
                }
                fr_auto_ratio = ratio;
            }
            return;
        }
        if (wait > idle + 5.0) {
            hybrid_share = std::min(0.95, hybrid_share + 0.05);
        } else if (idle > wait + 5.0) {
            hybrid_share = std::max(0.05, hybrid_share - 0.05); // keep admitting a few, so the cache follows the conversation
        }
        if (hybrid_share != old) {
            n_share_changes++;
            LLAMA_LOG_DEBUG("llama_moe_cache: hybrid share %.2f -> %.2f (CPU late %.1f us, idle %.1f us per call)\n", old, hybrid_share, wait, idle);
        }
        ctl_wait_us = ctl_idle_us = 0.0;
        ctl_calls = 0;
    }

    // FP4 hot set: the experts of a cold layer without the ones its hot pass computes (their pairs read zero slots), for the
    // planners. A copy: the callers' list stays per pair (token t, rank k at t*n_used + k: the CPU job's pairs read it so)
    std::vector<int32_t> kept_scratch;
    const std::vector<int32_t> & kept_ids(int32_t il, const std::vector<int32_t> & v) {
        if (il >= (int32_t) excl.size() || excl[il].empty()) {
            return v;
        }
        const std::vector<uint8_t> & x = excl[il];
        kept_scratch.clear();
        for (int32_t e : v) {
            if (!(e >= 0 && e < (int32_t) x.size() && x[e])) {
                kept_scratch.push_back(e);
            }
        }
        return kept_scratch;
    }

    // the first zero slot of a split layer's pairs (FP4 hot set), -1 without a hot set
    int32_t zero_slot(int32_t il) const {
        if (!has_hot || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return -1;
        }
        return groups[layers[il].ig].n_slots + (hybrid ? 1 : 0);
    }

    uint32_t pool_fit(int64_t n_tokens) const {
        if (!hybrid) {
            return (uint32_t) n_tokens;
        }
        int64_t act = INT64_MAX, n_exp = 0;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const layer & l = layers[il];
            // not the MTP layer's own small pool (32 slots on a 6 GB card): it switched the split off, and a 22-token follow-up uploaded
            // every missed expert of all layers (0.8 s instead of 0.3 on PCIe 4.0 x4)
            if (l.ig >= 0 && (il < n_main_layers || il >= n_model_layers)) {
                act   = std::min<int64_t>(act, groups[l.ig].n_act);
                n_exp = std::max<int64_t>(n_exp, l.slot_map->ne[1]);
            }
        }
        // a pool under 8 tokens' worth: no split helps (and recurrent memory needs more than a few tokens per ubatch)
        // also where the pool holds them: 9..32 tokens upload every miss, which costs time and flushes the experts decode uses; 8 share the misses
        // with the CPU. Long chat, ~22-token follow-ups, first token / decode of the turns: 5070 Ti at 8 GB with 16 GB of RAM 1.5 -> 0.24 s /
        // 39 -> 75 tok/s, 5060 Ti at 8 GB with 128 GB 0.70 -> 0.17 s / 68 -> 89, GTX 1070 1.4 -> 0.45 s / 26 -> 36; 5090 (all in VRAM) the same
        // (2026-12-27). LLAMA_MOE_SMALL_SPLIT=1: only where the pool is too small, 0: never
        static const bool always = !(getenv("LLAMA_MOE_SMALL_SPLIT") && atoi(getenv("LLAMA_MOE_SMALL_SPLIT")) == 1);
        if (n_tokens <= 8 || n_exp == 0 || (!always && std::min(n_tokens*n_expert_used, n_exp) <= act) || act < 8*(int64_t) n_expert_used) {
            return (uint32_t) n_tokens;
        }
        return 8;
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_act) {
            return nullptr;
        }
        return l.slot_map;
    }

    // GPU fetch: register every cache view with the address of its layer's experts in host memory (they must be registered
    // host memory, LLAMA_MOE_PIN_EXPS), a second stream for the admissions
    void inplace_init() {
        const char * why = nullptr;
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (bool (*)(const ggml_tensor *, const void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_fetch_register") : nullptr;
        auto fmax = reg ? (int (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_fetch_max_batch") : nullptr;
        int64_t mx = 8;
        if (fmax != nullptr) {
            for (const auto & [w, b] : bindings) {
                mx = std::min<int64_t>(mx, fmax((int) w->type));
            }
        }
        if (devices.size() != 1) {
            why = "more than one device";
        } else if (fn == nullptr || fmax == nullptr) {
            why = "the device's backend has no in-place expert reads";
        } else if (mx < 1) {
            why = "an expert type without MMVQ";
        } else if (arena && !arena->touch_only) {
            why = "the experts' RAM copy is an arena (store mode)";
        }
        for (const auto & [w, b] : bindings) {
            if (why) {
                break;
            }
            const layer & l = layers[b.il];
            for (const ggml_tensor * t : { l.b_up, l.b_gate, l.b_down, l.b_gate_up }) {
                if (t != nullptr) {
                    why = "expert biases";
                }
            }
            if (!why && !fn(b.cached, w->data)) {
                why = "the experts are not in registered host memory (LLAMA_MOE_PIN_EXPS)";
            }
        }
        if (why) {
            LLAMA_LOG_WARN("%s: in-place reads: off (%s)\n", __func__, why);
            return;
        }
        inplace_n   = atoi(getenv("LLAMA_MOE_INPLACE"));
        inplace_max = mx;
        if (const char * s = getenv("LLAMA_MOE_INPLACE_SHARE")) {
            inplace_share = std::clamp(atof(s), 0.0, 1.0);
        }
        LLAMA_LOG_INFO("%s: in-place reads: up to %d missed experts per layer, ubatches <= %d tokens, upload share %s\n", __func__,
            inplace_n, (int) inplace_max, inplace_share >= 0.0 ? std::to_string(inplace_share).c_str() : "auto");
    }

    void fetch_init() {
        const char * why = nullptr;
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (bool (*)(const ggml_tensor *, const void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_fetch_register") : nullptr;
        auto fmax = reg ? (int (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_fetch_max_batch") : nullptr;
        fetch_max = 8;
        if (fmax != nullptr) {
            for (const auto & [w, b] : bindings) {
                fetch_max = std::min<int64_t>(fetch_max, fmax((int) w->type));
            }
        }
        if (fn == nullptr || fmax == nullptr) {
            why = "the device's backend has no in-place expert reads";
        } else if (fetch_max < 1) {
            why = "an expert type without MMVQ";
        } else if (arena && !arena->touch_only) {
            why = "the experts' RAM copy is an arena (store mode)";
        }
        for (const auto & [w, b] : bindings) {
            if (why) {
                break;
            }
            const layer & l = layers[b.il];
            for (const ggml_tensor * t : { l.b_up, l.b_gate, l.b_down, l.b_gate_up }) {
                if (t != nullptr) {
                    why = "expert biases";
                }
            }
            if (!why && !fn(b.cached, w->data)) {
                why = "the experts are not in registered host memory (LLAMA_MOE_PIN_EXPS)";
            }
        }
        if (!why) {
            fb_backend = ggml_backend_dev_init(dev, nullptr);
            fb_event   = fb_backend ? ggml_backend_event_new(dev) : nullptr;
            if (!fb_backend || !fb_event) {
                why = "no second stream";
            }
        }
        if (why) {
            LLAMA_LOG_WARN("%s: GPU fetch: off (%s)\n", __func__, why);
            return;
        }
        fb_pend.resize(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            fb_pend[ig].assign(groups[ig].n_slots, 0);
        }
        // pinned staging: one async upload of the maps, one sync for every layer's selected experts
        {
            const size_t n_map = ggml_nelements(fmap_all);
            const size_t n_ids = (size_t) layers.size()*fetch_max*n_expert_used;
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
            fb_pin_buf.reset(ggml_backend_buft_alloc_buffer(hbt ? hbt : ggml_backend_cpu_buffer_type(), (n_map + n_ids)*sizeof(int32_t) + 64));
            if (!fb_pin_buf) {
                LLAMA_LOG_WARN("%s: GPU fetch: off (no staging buffer)\n", __func__);
                return;
            }
            fb_map_pin = (int32_t *) ggml_backend_buffer_get_base(fb_pin_buf.get());
            fb_ids_pin = fb_map_pin + n_map;
            fb_ids_off.assign(layers.size(), SIZE_MAX);
            fb_ids_n.assign(layers.size(), 0);
        }
        fe_event = ggml_backend_event_new(dev);
        if (!fe_event) {
            LLAMA_LOG_WARN("%s: GPU fetch: off (no event)\n", __func__);
            return;
        }
        fh_thread = std::thread([this] { fetch_loop(); });
        fetch = true;
        LLAMA_LOG_INFO("%s: GPU fetch: decode ubatches of up to %lld tokens read uncached experts in place from host memory, %.0f%% of the misses admitted between ubatches\n",
            __func__, (long long) fetch_max, 100.0*fetch_share);
    }

    ggml_tensor * fetch_slot_map(int32_t il, int64_t n_tokens) const {
        return fetch && n_tokens <= fetch_max && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 ? layers[il].fmap_dev : nullptr;
    }

    // before each ubatch: the previous decode graph's experts -> LRU and admissions; then the device maps for this one
    // admissions are published two rounds after they are queued (round r's copies run while rounds r and r+1 compute and
    // draft), so a graph never waits for copies queued just before it; a round's slots keep reading in place until then
    void fetch_publish(int keep) {
        ggml_backend_t be = devices[0].backend;
        while ((int) fb_rounds.size() > keep) {
            fb_round & r = fb_rounds.front();
            ggml_backend_event_wait(be, r.ev);
            for (const auto & p : r.slots) {
                fb_pend[p.first][p.second]--;
            }
            fb_free_ev.push_back(r.ev);
            fb_rounds.pop_front();
        }
    }

    void fetch_wait_helper() {
        lc_spin_watch sw("fh_busy", __LINE__);
        while (fh_busy.load(std::memory_order_acquire)) {
            std::this_thread::yield();
            sw.tick();
        }
    }

    // before each ubatch (after the helper is done with the previous decode graph): publish, then this ubatch's maps
    void fetch_begin(int64_t n_tokens) {
        if (!fetch) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        fetch_wait_helper();
        std::lock_guard<std::mutex> lock(mtx);
        ggml_backend_t be = devices[0].backend;
        if (n_tokens > fetch_max) {
            // the usual path reads the banks: every admission first
            fetch_publish(0);
            fetch_armed = false;
            t_fetch_us += ggml_time_us() - t0;
            return;
        }
        fetch_publish(1);
        // this decode ubatch's maps: cached and not being copied -> the slot, else read in place
        const int64_t n_exp = fmap_all->ne[0];
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || l.fmap_dev == nullptr) {
                continue;
            }
            const int32_t * sm = groups[l.ig].lru.slot_map[il];
            const std::vector<uint8_t> & pend = fb_pend[l.ig];
            int32_t * m = fb_map_pin + (size_t) l.fmap_row*n_exp;
            for (int64_t e = 0; e < ggml_nelements(l.fmap_dev); ++e) {
                const int32_t s = sm[e];
                m[e] = s >= 0 && !pend[s] ? s : -(int32_t) (e + 1);
            }
        }
        // the previous upload from the staging buffer is done: a whole graph ran after it, and the helper synchronized since
        ggml_backend_tensor_set_async(be, fmap_all, fb_map_pin, 0, ggml_nbytes(fmap_all));
        fetch_armed = true;
        n_fetch_ubatches++;
        t_fetch_us += ggml_time_us() - t0;
    }

    // after a decode graph is launched: queue the reads of its selected experts behind it, the helper does the rest
    void fetch_end() {
        if (!fetch || !fetch_armed) {
            return;
        }
        fetch_armed = false;
        const int64_t t0 = ggml_time_us();
        ggml_backend_t be = devices[0].backend;
        const size_t cap = (size_t) fetch_max*n_expert_used;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            const layer & l = layers[il];
            fb_ids_off[il] = SIZE_MAX;
            fb_ids_n[il] = 0;
            if (l.ig < 0 || l.fetch_ids == nullptr || l.fetch_ids->buffer == nullptr || (size_t) ggml_nelements(l.fetch_ids) > cap) {
                continue;
            }
            fb_ids_off[il] = (size_t) il*cap;
            fb_ids_n[il]   = ggml_nelements(l.fetch_ids);
            ggml_backend_tensor_get_async(be, l.fetch_ids, fb_ids_pin + fb_ids_off[il], 0, ggml_nbytes(l.fetch_ids));
        }
        ggml_backend_event_record(fe_event, be);
        t_fetch_end_us += ggml_time_us() - t0;
        fh_busy.store(true, std::memory_order_relaxed);
        fh_job.store(1, std::memory_order_release);
    }

    // helper thread: the graph's experts -> LRU, admissions queued on the second stream
    void fetch_loop() {
        for (;;) {
            int j;
            idle_wait([&] { return (j = fh_job.load(std::memory_order_acquire)) != 0; });
            if (j < 0) {
                return;
            }
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_synchronize(fe_event);
            {
                std::lock_guard<std::mutex> lock(mtx);
                fb_round r;
                for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
                    layer & l = layers[il];
                    if (fb_ids_off[il] == SIZE_MAX) {
                        continue;
                    }
                    group & g = groups[l.ig];
                    size_t n_hit = 0;
                    g.lru.plan_hybrid(il, fb_ids_pin + fb_ids_off[il], fb_ids_n[il], fetch_share, fb_fills, fb_rest, n_hit);
                    stats_small.hits   += n_hit;
                    stats_small.misses += fb_fills.size() + fb_rest.size();
                    n_fetch_inplace    += fb_fills.size() + fb_rest.size();
                    for (const auto & f : fb_fills) {
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t esz = w->nb[2];
                            ggml_backend_tensor_set_async(fb_backend, g.banks[ip], (const uint8_t *) w->data + f.expert*esz, f.slot*esz, esz);
                            stats_small.bytes += esz;
                        }
                        fb_pend[l.ig][f.slot]++;
                        r.slots.push_back({ l.ig, f.slot });
                    }
                }
                if (!r.slots.empty()) {
                    if (fb_free_ev.empty()) {
                        fb_free_ev.push_back(ggml_backend_event_new(ggml_backend_get_device(fb_backend)));
                    }
                    r.ev = fb_free_ev.back();
                    fb_free_ev.pop_back();
                    ggml_backend_event_record(r.ev, fb_backend);
                    n_fetch_admitted += r.slots.size();
                    fb_rounds.push_back(std::move(r));
                }
            }
            t_fetch_helper_us += ggml_time_us() - t0;
            fh_job.store(0, std::memory_order_relaxed);
            fh_busy.store(false, std::memory_order_release);
        }
    }

    ggml_tensor * shadow_slot_map(int32_t il) const {
        return shadow_gpu && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 ? layers[il].smap_dev : nullptr;
    }

    // GPU-only shadow: point the device slot maps at the cache as it is (uncached experts -> the zero slot)
    void shadow_gpu_begin() {
        std::vector<int32_t> m;
        for (layer & l : layers) {
            l.shadow_ids = nullptr;
            if (l.ig < 0 || l.smap_dev == nullptr) {
                continue;
            }
            const int32_t * hs = (const int32_t *) l.slot_map->data;
            m.assign(hs, hs + ggml_nelements(l.slot_map));
            for (int32_t & v : m) {
                v = v >= 0 ? v : (int32_t) groups[l.ig].n_slots;
            }
            ggml_backend_tensor_set(l.smap_dev, m.data(), 0, m.size()*sizeof(int32_t));
        }
    }

    // after the GPU-only shadow pass: read the selected experts, and read ahead the uncached ones that are not in RAM
    void shadow_gpu_end() {
        std::vector<int32_t> ids, drop;
        std::vector<std::pair<int32_t, std::vector<int32_t>>> lst;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            layer & l = layers[il];
            if (l.ig < 0 || l.shadow_ids == nullptr) {
                continue;
            }
            ids.resize(ggml_nelements(l.shadow_ids));
            ggml_backend_tensor_get(l.shadow_ids, ids.data(), 0, ids.size()*sizeof(int32_t));
            l.shadow_ids = nullptr;
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            const int32_t * hs = (const int32_t *) l.slot_map->data;
            drop.clear();
            for (int32_t e : ids) {
                if (e < 0 || e >= ggml_nelements(l.slot_map) || hs[e] >= 0) {
                    continue;
                }
                if (expert_resident(l, e)) {
                    n_shadow_ram++;
                } else {
                    drop.push_back(e);
                }
            }
            n_shadow_dropped += drop.size();
            if (!drop.empty()) {
                lst.emplace_back(il, drop);
            }
        }
        arena->touch_bulk(lst);
    }

    // the banks in one VMM buffer, each at a chunk-aligned offset; the largest group lends its last slots
    void lend_alloc(size_t chunk) {
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto falloc = (ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_alloc");
        ggml_backend_buffer_type_t buft = devices[0].buft;
        // every bank at a chunk-aligned offset (4 MiB: at most a few MiB of padding a bank), so any group can lend (lend_select,
        // after the fill: how much depends on whether the experts are resident)
        std::vector<std::pair<ggml_tensor *, size_t>> place;
        size_t off = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            for (ggml_tensor * bank : groups[ig].banks) {
                off = GGML_PAD(off, chunk);
                place.push_back({ bank, off });
                off += ggml_backend_buft_get_alloc_size(buft, bank);
            }
        }
        off = GGML_PAD(off, chunk);
        bank_buf.reset(falloc ? falloc(buft, off) : nullptr);
        if (!bank_buf) {
            LLAMA_LOG_ERROR("%s: slot lending: could not allocate %.0f MiB of VMM for the banks\n", __func__, off/1048576.0);
            throw std::runtime_error("failed to allocate the MoE cache banks (VMM)");
        }
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(bank_buf.get());
        for (auto & [t, o] : place) {
            GGML_ASSERT(ggml_backend_tensor_alloc(bank_buf.get(), t, base + o) == GGML_STATUS_SUCCESS);
        }
        for (ggml_tensor * t = ggml_get_first_tensor(bank_ctx.get()); t != nullptr; t = ggml_get_next_tensor(bank_ctx.get(), t)) {
            if (t->view_src != nullptr) {
                GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
            }
        }
        ggml_backend_buffer_clear(bank_buf.get(), 0);
        size_t raw = 0;
        for (const group & gg : groups) {
            for (const ggml_tensor * bank : gg.banks) {
                raw += ggml_nbytes(bank);
            }
        }
        LLAMA_LOG_INFO("%s: slot lending: %zu groups' banks in a VMM buffer of %.0f MiB (%.0f MiB of banks)\n", __func__,
            groups.size(), off/1048576.0, raw/1048576.0);
        lend_chunk = chunk;
    }

    // which slots are lent to prompt batches: flex_bytes, plus flex_extra when every expert is resident (the staging buffers of
    // the prompt copy overlap / layer streaming, which llama_context turns off otherwise)
    void lend_select() {
        if (!bank_buf || (flex_bytes == 0 && flex_extra == 0)) {
            return;
        }
        size_t need_min = flex_need > 0 ? flex_need : flex_bytes;
        if (experts_resident() || stream_reads_ok() || stream_mapped_ok() || stream_file_ok()) {
            flex_bytes += flex_extra;   // the staging buffers of the overlap / layer streaming
            need_min   += flex_extra;
            // layer-major carries kept in VRAM (LLAMA_LM_CARRY_VRAM_MIB, test switch): lent as far as the slots allow, not needed
            const char * lme = getenv("LLAMA_LAYER_MAJOR");
            if (lme && atoi(lme) > 0 && llama_lm_carry_vram_mib() > 0) {
                flex_bytes += llama_lm_carry_vram_mib() << 20;   // halved for F16 carries (llama_lm_carry_f16)
            }
        }
        const size_t chunk = lend_chunk;
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(bank_buf.get());
        // LLAMA_MOE_LEND_KEEP=<slots>: each lending group keeps at least this many slots (default 8 tokens' worth); layer-major
        // prompts on small cards lend nearly the whole cache to the compute buffers and the staging of one layer
        const char * lk = getenv("LLAMA_MOE_LEND_KEEP");
        // a small cache (8 GB card, ~2 GB of slots) may fall a few MiB short at 8 tokens' worth: halve what each group keeps (down to
        // one token's worth) before giving up, else the prompt batches' compute buffers find no room and long prompts fail (2026-12-11)
        int32_t lend_keep_min = lk ? std::max(1, atoi(lk)) : (int32_t) n_expert_used*8;
        const int32_t lend_keep_floor = lk ? lend_keep_min : std::max<int32_t>(1, (int32_t) n_expert_used);
        size_t covered = 0;
        for (;;) {
        std::vector<std::pair<size_t, int32_t>> by_size;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            size_t gb = 0;
            for (const ggml_tensor * bank : groups[ig].banks) {
                gb += ggml_nbytes(bank);
            }
            if (groups[ig].n_slots > 2*lend_keep_min) {
                by_size.push_back({ gb, (int32_t) ig });
            }
        }
        std::sort(by_size.rbegin(), by_size.rend());
        std::vector<int32_t> sel;
        for (const auto & [gb, ig] : by_size) {
            sel.push_back(ig);
        }
        // LLAMA_MOE_LEND_SPREAD=1 (test): every group lends the same fraction of its slots (the smallest that covers the bytes),
        // so each keeps its share and LLAMA_MOE_LEND_HOT can move its most used experts into the kept slots, as PolyStrata's
        // shrink_cache keeps the most valuable experts of the whole cache; the greedy rule below empties whole groups instead
        // (6 GB card, Qwen4: 4 groups, ~26 of 40 layers come back from every prompt with no cached expert)
        static const bool spread = getenv("LLAMA_MOE_LEND_SPREAD") && atoi(getenv("LLAMA_MOE_LEND_SPREAD")) != 0;
        auto lend_frac = [&](double f) {
            covered = 0;
            lend_grps.clear();
            for (int32_t ig : sel) {
                group & g = groups[ig];
                const int32_t n_lend = std::min<int32_t>((int32_t) std::ceil(f*g.n_slots), g.n_slots - lend_keep_min);
                if (n_lend <= 0) {
                    continue;
                }
                lend_grp lg;
                lg.ig   = ig;
                lg.keep = g.n_slots - n_lend;
                lg.n_lend = n_lend;
                lg.top    = g.n_slots;
                for (ggml_tensor * bank : g.banks) {
                    lg.off.push_back((size_t) ((uint8_t *) bank->data - base));
                }
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const size_t a = lg.off[ip] + (size_t) lg.keep*g.banks[ip]->nb[2];
                    const size_t b = lg.off[ip] + (size_t) g.n_slots*g.banks[ip]->nb[2];
                    const size_t a1 = GGML_PAD(a, chunk), b1 = b/chunk*chunk;
                    covered += b1 > a1 ? b1 - a1 : 0;
                }
                lend_grps.push_back(std::move(lg));
            }
        };
        if (spread) {
            double lo = 0.0, hi = 1.0;
            lend_frac(hi);
            if (covered >= flex_bytes) {
                for (int it = 0; it < 30; ++it) {
                    const double mid = 0.5*(lo + hi);
                    lend_frac(mid);
                    if (covered >= flex_bytes) hi = mid; else lo = mid;
                }
            }
            lend_frac(hi);
            if (covered >= flex_bytes || lend_keep_min <= lend_keep_floor) {
                break;
            }
            lend_keep_min = std::max(lend_keep_floor, lend_keep_min/2);
            continue;
        }
        // greedy, the largest group first: each lends what is still needed (plus two chunks per bank of rounding), keeping at least
        // lend_keep_min slots, until the whole chunks lent cover the bytes
        covered = 0;
        lend_grps.clear();
        for (int32_t ig : sel) {
            if (covered >= flex_bytes) {
                break;
            }
            group & g = groups[ig];
            size_t es = 0;
            for (const ggml_tensor * t : g.ref) {
                es += t->nb[2];
            }
            const size_t need = flex_bytes - covered;
            const int32_t n_lend = (int32_t) std::min<size_t>((need + g.ref.size()*2*chunk + es - 1)/es, g.n_slots - lend_keep_min);
            if (n_lend <= 0) {
                continue;
            }
            lend_grp lg;
            lg.ig   = ig;
            lg.keep = g.n_slots - n_lend;
            lg.n_lend = n_lend;
            lg.top    = g.n_slots;
            for (ggml_tensor * bank : g.banks) {
                lg.off.push_back((size_t) ((uint8_t *) bank->data - base));
            }
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t a = lg.off[ip] + (size_t) lg.keep*g.banks[ip]->nb[2];
                const size_t b = lg.off[ip] + (size_t) g.n_slots*g.banks[ip]->nb[2];
                const size_t a1 = GGML_PAD(a, chunk), b1 = b/chunk*chunk;
                covered += b1 > a1 ? b1 - a1 : 0;
            }
            lend_grps.push_back(std::move(lg));
        }
        if (covered >= flex_bytes || lend_keep_min <= lend_keep_floor) {
            break;
        }
        LLAMA_LOG_INFO("%s: slot lending: %.0f of %.0f MiB keeping %d slots per group; trying %d\n", __func__,
            covered/1048576.0, flex_bytes/1048576.0, lend_keep_min, std::max(lend_keep_floor, lend_keep_min/2));
        lend_keep_min = std::max(lend_keep_floor, lend_keep_min/2);
        }
        // short of the wanted headroom (a long -c leaves a small cache: Qwen4-35B, 16 GB card, -c 163840: 4224 of 4332 MiB, issue #11):
        // still lent when it covers the compute buffers' growth + 512 MiB; else off, and llama_context keeps prompts at the small ubatch
        if (covered < need_min) {
            LLAMA_LOG_WARN("%s: slot lending: only %.0f of %.0f MiB can be lent (%.0f needed), off\n", __func__,
                covered/1048576.0, flex_bytes/1048576.0, need_min/1048576.0);
            lend_grps.clear();
            return;
        }
        if (covered < flex_bytes) {
            LLAMA_LOG_WARN("%s: slot lending: %.0f of %.0f MiB can be lent (less headroom for prompt temporaries)\n", __func__,
                covered/1048576.0, flex_bytes/1048576.0);
            flex_bytes = covered;
        }
        if (lend_grps.empty()) {
            return;   // nothing to lend (KV on demand sets the banks up in the VMM buffer without slot lending)
        }
        for (const lend_grp & lg : lend_grps) {
            LLAMA_LOG_INFO("%s: slot lending: group %d lends slots %d-%d of %d\n", __func__, lg.ig, lg.keep, groups[lg.ig].n_slots - 1, groups[lg.ig].n_slots);
        }
        lend_ig = lend_grps[0].ig;
        lend_bytes = covered;
        {
            // the lent slots are mapped again after each prompt: in large pieces
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
            auto set_large = reg ? (void (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_set_large") : nullptr;
            if (set_large) {
                set_large(bank_buf.get());
            }
        }
        LLAMA_LOG_INFO("%s: slot lending: %zu groups lend %.0f MiB (whole %.0f MiB chunks) to prompt batches' compute buffers\n",
            __func__, lend_grps.size(), covered/1048576.0, chunk/1048576.0);
    }

    // the slot layout is about to change (mtx held, the GPU idle): waits for the admission thread's copies in flight, then drops
    // every queued and deferred swap; jobs it already took are dropped there (as_gen). Their slots stay empty, the next rounds fill them
    void as_drop_all() {
        if (db_swap <= 0 && db_async <= 0) {
            return;
        }
        std::lock_guard<std::mutex> lk_copy(as_copy_mtx);
        std::lock_guard<std::mutex> lk_q(as_mtx);
        const auto drop = [&](const as_job & j) {
            as_pend[j.ig][j.il*groups[j.ig].lru.n_expert + j.e] = 0;
            if (db_swap > 0) sw_spend[j.ig][j.s] = 0;
            n_as_stale++;
        };
        for (const as_job & j : as_queue) drop(j);
        for (const auto & d : sw_defer)   drop(d.first);
        as_queue.clear();
        sw_defer.clear();
        as_gen.fetch_add(1, std::memory_order_release);
    }

    // KV on demand: copy slot `from` of every bank of g into slot `to` (device to device)
    void od_move_slot(group & g, int32_t from, int32_t to) {
        ggml_init_params ip = { 2*g.banks.size()*ggml_tensor_overhead() + 256, nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        for (ggml_tensor * b : g.banks) {
            ggml_tensor * src = ggml_view_3d(ctx.get(), b, b->ne[0], b->ne[1], 1, b->nb[1], b->nb[2], (size_t) from*b->nb[2]);
            ggml_tensor * dst = ggml_view_3d(ctx.get(), b, b->ne[0], b->ne[1], 1, b->nb[1], b->nb[2], (size_t) to*b->nb[2]);
            GGML_ASSERT(ggml_backend_view_init(src) == GGML_STATUS_SUCCESS && ggml_backend_view_init(dst) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_copy(src, dst);
        }
    }

    // KV on demand: free at least `bytes` of VRAM for the KV cache; the pool with the largest share of its slots left gives its
    // last slot until whole chunks of its banks are unmapped (the pools keep their 4-token floor). Returns the bytes freed
    size_t vram_give(size_t bytes) {
        if (!od_banks || !bank_buf || bytes == 0) {
            return 0;
        }
        // slots lent to a prompt: the groups that lend do not give (their top slots are unmapped); the others do. A prompt of
        // several batches maps the later batches' KV pages while lent, else out of the lent VRAM, which the layer-major carries
        // then miss (lmd32: -b 8192, 5 of 8 carries in host memory, 6.2 vs 3.9 s per group). LLAMA_MOE_LENT_GIVE=0: refuse
        static const bool lent_give = !getenv("LLAMA_MOE_LENT_GIVE") || atoi(getenv("LLAMA_MOE_LENT_GIVE")) != 0;
        if (lend_out && !lent_give) {
            n_od_lent_refused++;   // slots are lent to a prompt: the KV pages were to be mapped by prepare() before it
            return 0;
        }
        if (db_async > 0 || (db_swap > 0 && arena && arena_excl)) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                LLAMA_LOG_WARN("llama_moe_cache: KV on demand: not with the doorbell async admission, nor the swap tier in store mode; nothing given\n");
            }
            return 0;
        }
        const int64_t t0 = ggml_time_us();
        wb_sync();
        ggml_backend_t be = devices[0].backend;
        fq_flush(be, true);
        ggml_backend_synchronize(be);
        std::lock_guard<std::mutex> lock(mtx);
        as_drop_all();
        refill_publish();   // refill copies in flight end before their slots move or are unmapped
        // exclusive store mode (tight RAM): an expert in a VRAM slot has no RAM copy; it is copied back before its slot goes (as
        // the slot lending does). Refusing here made a long prompt's KV pages fail (pcbox1 6 GB + 16 GB cgroup, 31k tokens, 12-21)
        size_t n_od_back = 0;
        auto save = [&](group & g, int32_t s, int32_t k) {
            uint8_t * dst[16];
            const int32_t vl = k / g.lru.n_expert, ve = k % g.lru.n_expert;
            if (!(arena && arena_excl) || layers[vl].experts.size() > 16 || arena->get(vl, 0, ve) != nullptr || !arena->claim_wb(vl, ve, dst)) {
                return;
            }
            for (size_t ip = 0; ip < layers[vl].experts.size(); ++ip) {
                ggml_tensor * bank = g.banks[ip];
                const size_t es  = layers[vl].experts[ip]->nb[2];
                const size_t off = (size_t) s*es;
                ggml_backend_tensor_get_async(be, bank, dst[ip], off, std::min(es + moe_arena::pad_after, ggml_nbytes(bank) - off));
            }
            ggml_backend_synchronize(be);   // before the slot is overwritten (a move) or unmapped
            n_od_back++;
        };
        static const int32_t min_tok = getenv("LLAMA_MOE_POOL_MIN_TOK") ? std::max(0, atoi(getenv("LLAMA_MOE_POOL_MIN_TOK"))) : 4;
        const size_t chunk = lend_chunk;
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(bank_buf.get());
        size_t freed = 0;
        while (freed < bytes) {
            group * pick = nullptr;
            double best = -1.0;
            for (group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                if (lend_out && std::any_of(lend_grps.begin(), lend_grps.end(), [&](const lend_grp & lg) { return &groups[lg.ig] == &g; })) {
                    continue;
                }
                const int32_t fl = std::min<int32_t>(g.n_slots, std::max<int32_t>(n_expert_used, min_tok*n_expert_used));
                const double r = (double) g.n_act/g.n_slots;
                if (g.n_act > fl && r > best) {
                    best = r;
                    pick = &g;
                }
            }
            if (pick == nullptr) {
                break;
            }
            group & g = *pick;
            moe_cache_lru & L = g.lru;
            const int32_t a = g.n_act - 1;
            // the pool loses its least valuable expert, not the one in its last slot: the victim is the least-used resident (the
            // fetch rule's decayed use) or the LRU head; the expert in slot a moves into the victim's slot (a copy in VRAM). Evicting
            // by position left some layers short for good (the fetch rule refills a layer only from its own residents): 58.7%
            // vs 62.9% pair hits at about the same cache
            int32_t v = -1;
            if (L.key_of[a] >= 0) {
                if (db_swap > 0) {
                    // the swap tier's routing counts: an empty slot, else the least routed expert
                    const std::vector<float> & cnt = sw_cnt[pick - groups.data()];
                    float vu = cnt[L.key_of[a]];
                    for (int32_t s = 0; s < a; ++s) {
                        const int32_t ks = L.key_of[s];
                        const float u = ks >= 0 ? cnt[ks] : -1.0f;
                        if (u < vu) {
                            v  = s;
                            vu = u;
                            if (ks < 0) break;
                        }
                    }
                } else if (L.fr_on && !L.fr_use.empty()) {
                    float vu = 0.0f;
                    for (int32_t s = 0; s < a; ++s) {
                        const int32_t ks = L.key_of[s];
                        if (ks >= 0 && (v < 0 || L.fr_use[ks] < vu)) {
                            v  = s;
                            vu = L.fr_use[ks];
                        }
                    }
                    if (v >= 0 && L.fr_use[L.key_of[a]] <= vu) {
                        v = -1;   // the expert in slot a is the least used: it goes
                    }
                } else {
                    for (int32_t s = L.head; s >= 0; s = L.next[s]) {
                        if (s == a) {
                            break;   // slot a is older than any other resident: it goes
                        }
                        if (L.key_of[s] >= 0) {
                            v = s;
                            break;
                        }
                        // an empty slot below a: the expert moves there
                        if (s < a) {
                            v = s;
                            break;
                        }
                    }
                }
            }
            if (v >= 0) {
                const int32_t kv = L.key_of[v];
                if (kv >= 0) {
                    save(g, v, kv);
                    if (L.slot_map[kv / L.n_expert] != nullptr) {
                        L.slot_map[kv / L.n_expert][kv % L.n_expert] = -1;
                    }
                    n_od_evicted++;
                }
                od_move_slot(g, a, v);
                const int32_t ka = L.key_of[a];
                L.key_of[v] = ka;
                if (L.slot_map[ka / L.n_expert] != nullptr) {
                    L.slot_map[ka / L.n_expert][ka % L.n_expert] = v;
                }
                L.key_of[a] = -1;
                L.touch(v);
                n_od_moved++;
            } else if (L.key_of[a] >= 0) {
                const int32_t k = L.key_of[a];
                save(g, a, k);
                if (L.slot_map[k / L.n_expert] != nullptr) {
                    L.slot_map[k / L.n_expert][k % L.n_expert] = -1;
                }
                L.key_of[a] = -1;
                n_od_evicted++;
            }
            L.unlink(a);
            g.n_act = a;
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const ggml_tensor * b = g.banks[ip];
                const size_t es  = b->nb[2];
                const size_t off = (size_t) ((uint8_t *) b->data - base);
                // the slot after the last live one stays mapped (the MMQ padding past an expert reads into it)
                const size_t lo = std::min(GGML_PAD((size_t) (a + 1)*es, chunk), g.od_end[ip]);
                if (lo < g.od_end[ip]) {
                    vmm_remap(bank_buf.get(), off + lo, g.od_end[ip] - lo, false);
                    freed += g.od_end[ip] - lo;
                    g.od_end[ip] = lo;
                }
            }
        }
        for (group & g : groups) {
            g.lru.n_live = g.n_act;
            g.lru.fr_cap = -1;   // the fetch rule's per-layer caps from the live slots
        }
        n_od_gives++;
        od_given += freed;
        LLAMA_LOG_INFO("llama_moe_cache: KV on demand: gave %.0f MiB (asked %.0f) in %.1f ms; %.0f MiB given in all (%zu experts moved, %zu evicted, %zu copied back to RAM now)\n",
            freed/1048576.0, bytes/1048576.0, (ggml_time_us() - t0)/1000.0, od_given/1048576.0, n_od_moved, n_od_evicted, n_od_back);
        return freed;
    }

    // KV on demand: the KV cache unmapped `bytes`; the pool with the smallest share of its slots left maps its next slot again
    // (an empty slot at the LRU head), as long as the chunks mapped stay within `bytes`. Returns the bytes mapped
    size_t vram_take(size_t bytes) {
        if (!od_banks || !bank_buf || bytes == 0 || lend_out) {
            return 0;
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_synchronize(devices[0].backend);
        std::lock_guard<std::mutex> lock(mtx);
        const size_t chunk = lend_chunk;
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(bank_buf.get());
        size_t mapped = 0;
        std::vector<bool> full(groups.size(), false);
        while (true) {
            int32_t pick = -1;
            double best = 2.0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.n_slots == 0 || full[ig] || g.n_act >= g.n_slots) {
                    continue;
                }
                const double r = (double) g.n_act/g.n_slots;
                if (r < best) {
                    best = r;
                    pick = (int32_t) ig;
                }
            }
            if (pick < 0) {
                break;
            }
            group & g = groups[pick];
            // the chunks this slot (and the one after it) needs
            size_t need = 0;
            std::vector<size_t> lo(g.banks.size());
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t es = g.banks[ip]->nb[2];
                const size_t hi = (size_t) g.n_slots*es/chunk*chunk;
                lo[ip] = std::min(GGML_PAD((size_t) (g.n_act + 2)*es, chunk), hi);
                need  += lo[ip] > g.od_end[ip] ? lo[ip] - g.od_end[ip] : 0;
            }
            if (mapped + need > bytes) {
                full[pick] = true;
                continue;
            }
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                if (lo[ip] > g.od_end[ip]) {
                    const size_t off = (size_t) ((uint8_t *) g.banks[ip]->data - base);
                    if (vmm_remap(bank_buf.get(), off + g.od_end[ip], lo[ip] - g.od_end[ip], true) == 0) {
                        throw std::runtime_error("MoE cache: KV on demand: the slots given back could not be mapped again");
                    }
                    ggml_backend_tensor_memset(g.banks[ip], 0, g.od_end[ip], lo[ip] - g.od_end[ip]);
                    g.od_end[ip] = lo[ip];
                }
            }
            mapped += need;
            g.lru.push_head(g.n_act);
            g.n_act++;
        }
        for (group & g : groups) {
            g.lru.n_live = g.n_act;
            g.lru.fr_cap = -1;
        }
        od_given -= std::min(od_given, mapped);
        LLAMA_LOG_INFO("llama_moe_cache: KV on demand: took back %.0f MiB (of %.0f freed) in %.1f ms; %.0f MiB given now\n",
            mapped/1048576.0, bytes/1048576.0, (ggml_time_us() - t0)/1000.0, od_given/1048576.0);
        return mapped;
    }

    size_t flex_lendable() const {
        if (lend_ig < 0 || lend_out) {
            return 0;
        }
        size_t sum = 0;
        for (const lend_grp & lg : lend_grps) {
            const group & g = groups[lg.ig];
            const int32_t top  = od_banks ? g.n_act : lg.top;
            const int32_t keep = od_banks ? std::max<int32_t>(1, g.n_act - lg.n_lend) : lg.keep;
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t a1 = GGML_PAD(lg.off[ip] + (size_t) keep*g.banks[ip]->nb[2], lend_chunk);
                const size_t b1 = (lg.off[ip] + (size_t) top*g.banks[ip]->nb[2])/lend_chunk*lend_chunk;
                sum += b1 > a1 ? b1 - a1 : 0;
            }
        }
        return sum;
    }

    // want: how many bytes this prompt batch needs (0: everything that can be lent)
    void flex_release(size_t want) {
        if (lend_ig < 0 || lend_out) {
            return;
        }
        const double lf = want > 0 && want < flex_bytes ? (double) want/flex_bytes : 1.0;
        const auto part = [&](const lend_grp & lg) {   // slots group lg lends now; whole chunks are unmapped: up to two per bank more
            if (lf >= 1.0) {
                return lg.n_lend;
            }
            const group & g = groups[lg.ig];
            size_t es = 0;
            for (const ggml_tensor * bank : g.banks) {
                es += bank->nb[2];
            }
            return std::min<int32_t>(lg.n_lend, (int32_t) std::ceil(lf*lg.n_lend) + (int32_t) ((2*lend_chunk*g.banks.size() + es - 1)/es));
        };
        const int64_t t0 = ggml_time_us();
        wb_sync();
        ggml_backend_t be = devices[0].backend;
        fq_flush(be, true);
        ggml_backend_synchronize(be);
        std::lock_guard<std::mutex> lock(mtx);
        as_drop_all();
        if (od_banks) {
            // KV on demand: the pools' active ends moved; lend the same number of slots from the top of each active range
            size_t short_slots = 0;
            for (lend_grp & lg : lend_grps) {
                const group & g = groups[lg.ig];
                lg.top  = g.n_act;
                const int32_t n_now = part(lg);
                lg.keep = std::max<int32_t>(1, g.n_act - n_now);
                short_slots += (size_t) (n_now - (lg.top - lg.keep));
            }
            if (short_slots > 0) {
                n_od_lend_short++;
            }
        } else {
            for (lend_grp & lg : lend_grps) {
                lg.keep = std::max<int32_t>(1, groups[lg.ig].n_slots - part(lg));
            }
        }
        uint8_t * dst[16];
        size_t n_back = 0, n_ev = 0;
        static const bool refill_on = getenv("LLAMA_MOE_LEND_REFILL") && atoi(getenv("LLAMA_MOE_LEND_REFILL")) != 0;
        static const bool rf_file_on = !getenv("LLAMA_MOE_LEND_REFILL") || atoi(getenv("LLAMA_MOE_LEND_REFILL")) != 0;
        if (rf_file_on && !rf_reader && !experts_resident() && stream_file_ok()) {
            rf_reader = std::make_unique<llama_mapped_reader>();
            rf_file   = true;
        }
        const bool refill = rf_file || (refill_on && experts_resident() && !(arena && arena_excl));
        // LLAMA_MOE_LEND_HOT=1 (test, 2026-12-20): the lend takes a fixed physical range (on the 6 GB card about half the
        // cache), so it evicted whatever sat there and decode refilled it by misses (uploads on the critical path). First the
        // most used experts of the lent range move (copies in VRAM) into the slots of the least used of the kept range (empty
        // slots first), so the lend evicts the coldest instead
        static const bool lend_hot = getenv("LLAMA_MOE_LEND_HOT") && atoi(getenv("LLAMA_MOE_LEND_HOT")) != 0;
        if (lend_hot && !(arena && arena_excl)) {
            const int64_t th0 = ggml_time_us();
            for (const lend_grp & lg : lend_grps) {
                group & g = groups[lg.ig];
                moe_cache_lru & L = g.lru;
                if (!L.fr_on || L.fr_use.empty()) {
                    continue;
                }
                std::vector<std::pair<float, int32_t>> hot, cold;   // (use, slot)
                for (int32_t s = lg.keep; s < lg.top; ++s) {
                    if (L.key_of[s] >= 0) hot.push_back({ L.fr_use[L.key_of[s]], s });
                }
                for (int32_t s = std::max<int32_t>(L.t_n, 0); s < lg.keep; ++s) {
                    cold.push_back({ L.key_of[s] >= 0 ? L.fr_use[L.key_of[s]] : -1.0f, s });
                }
                std::sort(hot.begin(),  hot.end(),  [](const auto & a, const auto & b) { return a.first > b.first; });
                std::sort(cold.begin(), cold.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
                for (size_t i = 0; i < hot.size() && i < cold.size() && hot[i].first > cold[i].first; ++i) {
                    const int32_t a = hot[i].second, v = cold[i].second;
                    const int32_t kv = L.key_of[v];
                    if (kv >= 0) {
                        if (L.slot_map[kv / L.n_expert] != nullptr) {
                            L.slot_map[kv / L.n_expert][kv % L.n_expert] = -1;
                        }
                        L.key_of[v] = -1;
                        n_lend_hot_evicted++;
                    }
                    od_move_slot(g, a, v);
                    const int32_t ka = L.key_of[a];
                    L.key_of[v] = ka;
                    if (L.slot_map[ka / L.n_expert] != nullptr) {
                        L.slot_map[ka / L.n_expert][ka % L.n_expert] = v;
                    }
                    L.key_of[a] = -1;
                    L.touch(v);
                    n_lend_hot_moved++;
                }
            }
            lend_hot_us += ggml_time_us() - th0;
        }
        refill_publish();
        refill_keys.assign(lend_grps.size(), {});
        refill_pending = false;
        rf_ok = refill;
        tail_cnt.clear();
        tail_seen.clear();
        rf_grp = 0; rf_pos = 0;
        for (size_t il_g = 0; il_g < lend_grps.size(); ++il_g) {
            const lend_grp & lg = lend_grps[il_g];
            group & g = groups[lg.ig];
            for (int32_t s = lg.keep; s < lg.top; ++s) {
                const int32_t k = g.lru.key_of[s];
                if (k >= 0 && refill) {
                    refill_keys[il_g].push_back(k);
                }
                if (k >= 0) {
                    const int32_t vl = k / g.lru.n_expert, ve = k % g.lru.n_expert;
                    // exclusive store mode: an expert in a VRAM slot has no RAM copy; copy it back (else it is read from the SSD later)
                    if (arena && arena_excl && layers[vl].experts.size() <= 16 && arena->get(vl, 0, ve) == nullptr && arena->claim_wb(vl, ve, dst)) {
                        for (size_t ip = 0; ip < layers[vl].experts.size(); ++ip) {
                            ggml_tensor * bank = g.banks[ip];
                            const size_t es  = layers[vl].experts[ip]->nb[2];
                            const size_t off = (size_t) s*es;
                            ggml_backend_tensor_get_async(be, bank, dst[ip], off, std::min(es + moe_arena::pad_after, ggml_nbytes(bank) - off));
                        }
                        n_back++;
                    }
                    if (g.lru.slot_map[vl] != nullptr) {
                        g.lru.slot_map[vl][ve] = -1;
                    }
                    g.lru.key_of[s] = -1;
                    n_ev++;
                }
                g.lru.unlink(s);
            }
        }
        ggml_backend_synchronize(be);
        for (const lend_grp & lg : lend_grps) {
            group & g = groups[lg.ig];
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t es = g.banks[ip]->nb[2];
                const size_t a = (size_t) lg.keep*es, b = od_banks ? g.od_end[ip] : lend_end(lg, ip) - lg.off[ip];
                if (b > a) {
                    vmm_remap(bank_buf.get(), lg.off[ip] + a, b - a, false);
                }
            }
        }
        lend_out = true;
        n_flex_release++;
        n_flex_back += n_back;
        n_flex_evicted += n_ev;
        flex_us += ggml_time_us() - t0;
    }

    size_t lend_end(const lend_grp & lg, size_t ip) const {
        const group & g = groups[lg.ig];
        return lg.end.empty() ? lg.off[ip] + (size_t) g.n_slots*g.banks[ip]->nb[2] : lg.end[ip];
    }

    // without KV on demand: what grew since the load (kernels loaded on first use, captured graphs) can leave less free VRAM than the lent slots
    // need, on a card with a thin margin. The top (empty) slots then stay out of the cache for good, instead of failing every request from here on
    // (8 GB card + 16 GB of RAM, no drafts, a 16k prompt after 25 questions: 16 MiB short, 2026-12-27)
    void restore_shrink() {
        size_t free_b = 0, total_b = 0, need = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(devices[0].backend), &free_b, &total_b);
        const size_t chunk = lend_chunk, margin = (size_t) 64 << 20;
        const auto whole = [&](size_t a, size_t b) { a = GGML_PAD(a, chunk); b = b/chunk*chunk; return b > a ? b - a : 0; };
        for (const lend_grp & lg : lend_grps) {
            for (size_t ip = 0; ip < lg.off.size(); ++ip) {
                need += whole(lg.off[ip] + (size_t) lg.keep*groups[lg.ig].banks[ip]->nb[2], lend_end(lg, ip));
            }
        }
        if (need + margin <= free_b) {
            return;
        }
        const size_t short_b = need + margin - free_b;
        size_t given = 0;
        std::vector<size_t> order(lend_grps.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
            return lend_grps[x].top - lend_grps[x].keep > lend_grps[y].top - lend_grps[y].keep; });
        for (size_t oi = 0; oi < order.size() && given < short_b; ++oi) {
            lend_grp & lg = lend_grps[order[oi]];
            group & g = groups[lg.ig];
            for (size_t ip = lg.end.size(); ip < lg.off.size(); ++ip) {
                lg.end.push_back((lg.off[ip] + (size_t) g.n_slots*g.banks[ip]->nb[2])/chunk*chunk);
            }
            while (given < short_b && lg.top > lg.keep + 1) {
                const int32_t a = --lg.top;   // lent: empty and unlinked
                for (size_t ip = 0; ip < lg.off.size(); ++ip) {
                    // one slot more stays mapped: the MMQ padding past an expert reads the next slot
                    const size_t lo = std::min(GGML_PAD(lg.off[ip] + (size_t) (a + 1)*g.banks[ip]->nb[2], chunk), lg.end[ip]);
                    given += lg.end[ip] - lo;
                    lg.end[ip] = lo;
                }
            }
            g.n_act = lg.top;
            g.lru.n_live = g.n_act;
            g.lru.fr_cap = -1;
        }
        n_restore_short++;
        restore_short_bytes += given;
        LLAMA_LOG_WARN("llama_moe_cache: slot lending: %.0f MiB of the lent slots stay out of the cache (free %.0f MiB, mapping them again needs %.0f + %.0f)\n",
            given/1048576.0, free_b/1048576.0, need/1048576.0, margin/1048576.0);
    }

    void flex_restore() {
        if (lend_ig < 0 || !lend_out) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::lock_guard<std::mutex> lock(mtx);
        {
            // the prompt batches' temporaries grew the backend's memory pool: give that memory back first
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto ftrim = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
            if (ftrim) {
                ftrim(devices[0].backend);
            }
        }
        if (od_banks) {
            // KV on demand: a prompt of several batches maps the later batches' KV pages while the slots are lent (vram_give
            // refuses then), out of the VRAM the lend freed: what no longer fits stays given to the KV cache, the top (empty)
            // slots of the lending groups, instead of failing the remap (lmd31: -b 8192, 31k prompt, 2026-12-21)
            const size_t chunk = lend_chunk;
            size_t need = 0;
            for (const lend_grp & lg : lend_grps) {
                const group & g = groups[lg.ig];
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const size_t a = GGML_PAD((size_t) lg.keep*g.banks[ip]->nb[2], chunk);
                    need += g.od_end[ip] > a ? g.od_end[ip] - a : 0;
                }
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices[0].backend), &free_b, &total_b);
            const size_t margin = (size_t) 64 << 20;
            if (need + margin > free_b) {
                size_t short_b = need + margin - free_b, given = 0;
                std::vector<size_t> order(lend_grps.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
                    return lend_grps[x].top - lend_grps[x].keep > lend_grps[y].top - lend_grps[y].keep; });
                for (size_t oi = 0; oi < order.size() && given < short_b; ++oi) {
                    lend_grp & lg = lend_grps[order[oi]];
                    group & g = groups[lg.ig];
                    while (given < short_b && g.n_act > lg.keep + 1) {
                        const int32_t a = g.n_act - 1;   // lent: empty and unlinked
                        g.n_act = a;
                        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                            const size_t es = g.banks[ip]->nb[2];
                            const size_t lo = std::min(GGML_PAD((size_t) (a + 1)*es, chunk), g.od_end[ip]);
                            given += g.od_end[ip] - lo;
                            g.od_end[ip] = lo;
                        }
                    }
                    lg.top = std::min(lg.top, g.n_act);
                }
                for (group & g : groups) {
                    g.lru.n_live = g.n_act;
                    g.lru.fr_cap = -1;
                }
                od_given += given;
                n_restore_short++;
                restore_short_bytes += given;
                LLAMA_LOG_INFO("llama_moe_cache: slot lending: %.0f MiB of the lent slots stay with the KV cache (free %.0f MiB, the remap needs %.0f)\n",
                    given/1048576.0, free_b/1048576.0, need/1048576.0);
            }
        }
        if (!od_banks) {
            restore_shrink();
        }
        for (const lend_grp & lg : lend_grps) {
            group & g = groups[lg.ig];
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t es = g.banks[ip]->nb[2];
                const size_t off = (size_t) lg.keep*es, end = od_banks ? g.od_end[ip] : lend_end(lg, ip) - lg.off[ip];
                const size_t sz = end > off ? end - off : 0;
                if (sz > 0 && vmm_remap(bank_buf.get(), lg.off[ip] + off, sz, true) == 0 && sz >= 2*vmm_chunk_size()) {
                    throw std::runtime_error("MoE cache: the lent slots could not be mapped again after a prompt batch");
                }
                if (sz > 0) {
                    ggml_backend_tensor_memset(g.banks[ip], 0, off, sz);  // the MMQ padding past an expert reads the next slot
                }
            }
            for (int32_t s = lg.top - 1; s >= lg.keep; --s) {
                g.lru.push_head(s);
            }
        }
        lend_out = false;
        static const bool tail_on = getenv("LLAMA_MOE_REFILL_TAIL") && atoi(getenv("LLAMA_MOE_REFILL_TAIL")) != 0;
        if (tail_on && rf_ok && !tail_cnt.empty() && refill_keys.size() == lend_grps.size()) {
            for (size_t il_g = 0; il_g < lend_grps.size(); ++il_g) {
                const group & g = groups[lend_grps[il_g].ig];
                const int32_t ne = g.lru.n_expert;
                std::vector<std::pair<int32_t, int32_t>> c;   // (-count, key)
                for (int32_t il : g.layers) {
                    if (il < 0 || il >= (int32_t) tail_cnt.size() || tail_cnt[il].empty() || g.lru.slot_map[il] == nullptr) {
                        continue;
                    }
                    for (int32_t e = 0; e < ne && e < (int32_t) tail_cnt[il].size(); ++e) {
                        if (tail_cnt[il][e] > 0 && g.lru.slot_map[il][e] < 0) {
                            c.push_back({ -tail_cnt[il][e], il*ne + e });
                        }
                    }
                }
                std::sort(c.begin(), c.end());
                std::vector<int32_t> keys;
                std::unordered_set<int32_t> in;
                for (const auto & [n, k] : c) {
                    keys.push_back(k);
                    in.insert(k);
                }
                n_tail_keys += keys.size();
                for (int32_t k : refill_keys[il_g]) {
                    if (!in.count(k)) {
                        keys.push_back(k);
                    }
                }
                refill_keys[il_g].swap(keys);
            }
        }
        for (const auto & v : refill_keys) {
            refill_pending = refill_pending || !v.empty();
        }
        flex_us += ggml_time_us() - t0;
    }

    // the experts the last lend evicted, back into empty slots (async uploads on the compute stream: the graphs queued after
    // them read the slots only after the copies); from pinned host memory (experts_resident, checked at the release)
    // the previous batch's copies are done: its slots become visible (unless the slot was taken or the expert came back since)
    // the expert selections of a prompt ubatch near the end of the prompt (LLAMA_MOE_REFILL_TAIL): counted once per layer and
    // ubatch (the gate, up and down copies of a layer pass the same ids)
    void prompt_tail(const ggml_tensor * w, const int32_t * ids, int64_t n_used, int64_t n_tok, size_t nb0, size_t nb1, int32_t ub) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const int32_t il = it->second.il;
        std::lock_guard<std::mutex> lock(mtx);
        if ((int32_t) tail_cnt.size() <= il) {
            tail_cnt.resize(layers.size());
            tail_seen.resize(layers.size(), -1);
        }
        if (il >= (int32_t) tail_cnt.size() || tail_seen[il] == ub) {
            return;
        }
        tail_seen[il] = ub;
        auto & c = tail_cnt[il];
        if (c.empty()) {
            if (layers[il].experts.empty()) {
                return;
            }
            c.assign((size_t) layers[il].experts[0]->ne[2], 0);
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                const int32_t e = ids[t*(nb1/sizeof(int32_t)) + k*(nb0/sizeof(int32_t))];
                if (e >= 0 && e < (int32_t) c.size()) {
                    c[e]++;
                }
            }
        }
    }

    void refill_publish() {
        if (rf_inflight.empty()) {
            return;
        }
        ggml_backend_event_synchronize(rf_ev);
        for (const rf_item & it : rf_inflight) {
            group & g = groups[it.ig];
            int32_t * map = g.lru.slot_map[it.il];
            if (db_swap > 0) {   // the swap tier may use the slot and the expert again (see refill_step)
                sw_spend[it.ig][it.sl] = 0;
                as_pend[it.ig][it.k]   = 0;
            }
            g.lru.reserve(it.sl, false);
            if (g.lru.key_of[it.sl] != it.k) {
                continue;
            }
            if (map == nullptr || map[it.e] >= 0) {
                g.lru.key_of[it.sl] = -1;   // came back by a miss meanwhile: the slot stays empty
                continue;
            }
            map[it.e] = it.sl;
            n_refilled++;
        }
        rf_inflight.clear();
    }

    struct rf_read { const uint8_t * src; ggml_tensor * bank; size_t off, size; };
    // file -> 64 MiB of host memory (8 threads, one expert tensor a read) -> the slots
    void refill_read(const std::vector<rf_read> & reads) {
        const size_t al = llama_mapped_reader::align;
        size_t cap = (size_t) 64 << 20;
        for (const auto & rd : reads) {
            cap = std::max(cap, rd.size + 2*al);
        }
        std::vector<uint8_t> mem(cap + al);
        uint8_t * buf = (uint8_t *) GGML_PAD((uintptr_t) mem.data(), al);
        struct job { int f; uint64_t a0; size_t len, skip, pos; };
        for (size_t i0 = 0; i0 < reads.size(); ) {
            std::vector<job> jobs;
            size_t used = 0, i1 = i0;
            for (; i1 < reads.size(); ++i1) {
                int f; uint64_t o;
                job j = { -1, 0, 0, 0, used };
                if (rf_reader->find(reads[i1].src, reads[i1].size, f, o)) {
                    const uint64_t a0 = o & ~(uint64_t) (al - 1);
                    const size_t skip = (size_t) (o - a0);
                    j = { f, a0, GGML_PAD(skip + reads[i1].size, al), skip, used };
                } else {
                    j.len = GGML_PAD(reads[i1].size, al);
                }
                if (used + j.len > cap) {
                    break;
                }
                used += j.len;
                jobs.push_back(j);
            }
            std::atomic<size_t> next{0};
            const auto work = [&]() {
                for (size_t k; (k = next.fetch_add(1)) < jobs.size(); ) {
                    const job & j = jobs[k];
                    const rf_read & rd = reads[i0 + k];
                    if (j.f < 0 || rf_reader->read(j.f, j.a0, j.len, buf + j.pos) < j.skip + rd.size) {
                        memcpy(buf + j.pos + j.skip, rd.src, rd.size);   // from the mapping
                    }
                }
            };
            std::vector<std::thread> th;
            for (size_t t = 1; t < std::min<size_t>(8, jobs.size()); ++t) {
                th.emplace_back(work);
            }
            work();
            for (auto & t : th) {
                t.join();
            }
            for (size_t k = 0; k < jobs.size(); ++k) {
                const rf_read & rd = reads[i0 + k];
                ggml_backend_tensor_set_async(rf_backend, rd.bank, buf + jobs[k].pos + jobs[k].skip, rd.off, rd.size);
            }
            ggml_backend_synchronize(rf_backend);
            i0 = i1;
        }
    }

    void refill_step(int64_t n_tokens) {
        if ((!refill_pending && rf_inflight.empty()) || lend_out) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::lock_guard<std::mutex> lock(mtx);
        refill_publish();
        // a batch past the decode sizes uploads every miss and may need every slot of a small group: the refill goes on with the next small one
        if (!refill_pending || n_tokens > 8) {
            refill_us += ggml_time_us() - t0;
            return;
        }
        if (rf_backend == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
            rf_backend = ggml_backend_dev_init(dev, nullptr);
            rf_ev      = rf_backend ? ggml_backend_event_new(dev) : nullptr;
            if (rf_backend == nullptr || rf_ev == nullptr) {
                refill_pending = false;
                return;
            }
        }
        static const int n_batch = std::max(1, getenv("LLAMA_MOE_LEND_REFILL") && atoi(getenv("LLAMA_MOE_LEND_REFILL")) > 1 ?
            atoi(getenv("LLAMA_MOE_LEND_REFILL")) : 64);
        int n = 0;
        std::vector<rf_read> reads;
        while ((n < n_batch || rf_file) && rf_grp < lend_grps.size() && rf_grp < refill_keys.size()) {
            if (rf_pos >= refill_keys[rf_grp].size()) {
                rf_grp++; rf_pos = 0;
                continue;
            }
            const int32_t ig = lend_grps[rf_grp].ig;
            group & g = groups[ig];
            const int32_t k = refill_keys[rf_grp][rf_pos++];
            const int32_t il = k / g.lru.n_expert, e = k % g.lru.n_expert;
            int32_t * map = g.lru.slot_map[il];
            const int32_t sl = g.lru.head;
            if (map == nullptr || map[e] >= 0) {
                continue;
            }
            if (db_swap > 0 && as_pend[ig][k]) {
                continue;   // the swap tier is copying this expert in
            }
            if (sl < 0 || g.lru.key_of[sl] >= 0 || (db_swap > 0 && sw_spend[ig][sl])) {
                rf_grp = refill_keys.size();   // no empty slot left: done
                break;
            }
            if (db_swap > 0) {
                // until refill_publish: not a victim of the swap tier (two copies into one slot), nor copied in twice
                sw_spend[ig][sl] = 1;
                as_pend[ig][k]   = 1;
            }
            const layer & l = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const size_t nb2 = l.experts[ip]->nb[2];
                const uint8_t * src = (const uint8_t *) l.experts[ip]->data + (size_t) e*nb2;
                if (rf_file) {
                    reads.push_back({ src, g.banks[ip], (size_t) sl*nb2, nb2 });
                } else {
                    ggml_backend_tensor_set_async(rf_backend, g.banks[ip], src, (size_t) sl*nb2, nb2);
                }
                refill_bytes += nb2;
            }
            g.lru.key_of[sl] = k;   // taken; mapped once the copy is done (refill_publish)
            g.lru.reserve(sl, true);
            g.lru.touch(sl);
            rf_inflight.push_back({ ig, il, e, sl, k });
            n++;
        }
        if (!reads.empty()) {
            refill_read(reads);
        }
        if (!rf_inflight.empty()) {
            ggml_backend_event_record(rf_ev, rf_backend);
        }
        if (rf_grp >= lend_grps.size() || rf_grp >= refill_keys.size()) {
            refill_pending = false;
            refill_keys.clear();
        }
        // LLAMA_MOE_REFILL_SYNC=1 (test, 2026-12-21): the whole refill in one go before the first decode step, the link to itself
        // (6 GB card, x4: ~2 GB in ~0.3 s), instead of beside decode's miss uploads (lmd25/26: no gain at 16-256 per step)
        static const bool rf_sync = getenv("LLAMA_MOE_REFILL_SYNC") && atoi(getenv("LLAMA_MOE_REFILL_SYNC")) != 0;
        if ((rf_sync || rf_file) && !rf_inflight.empty()) {
            ggml_backend_synchronize(rf_backend);
            refill_publish();
        }
        refill_us += ggml_time_us() - t0;
    }

    size_t vmm_chunk_size() const {
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fchunk = (size_t (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_chunk");
        return fchunk ? fchunk(devices[0].buft) : 0;
    }

    // every expert outside VRAM is in host memory the GPU reads by DMA without faults: store mode with a complete fill, or the
    // experts' own memory pinned and registered (LLAMA_MOE_PIN_EXPS); a file mapping is not (copies fault from the SSD)
    // unset: on when the arena holds at least 60% of the experts (pcbox1 128 GB + 5090, Maya-S, 69%: 15.7k tokens 30-40 -> 20-26 s;
    // pcbox 32 GB + 5070 Ti, Qwen3.8 IQ3_S, 40%: the SSD bounds both, 16k 48 s either way, decode -3%); 1: always, 0: never
    // the experts are read from the file's pages, and the RAM can hold them: Qwen4 by default (LLAMA_MOE_STREAM_MAPPED=0: off, 1: any model)
    bool stream_mapped_ok() const {
        const char * e = getenv("LLAMA_MOE_STREAM_MAPPED");
        if ((e ? atoi(e) == 0 : !arch_q4) || arena_store || devices.size() != 1) {
            return false;
        }
        size_t n = 0;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : l.experts) {
                n += ggml_nbytes(t);
            }
        }
        return n + ((size_t) 2 << 30) <= llama_moe_ram_limit();
    }
    // the experts are read from a file mapping larger than the RAM can hold: each streamed layer is read from the file itself in large
    // parallel pieces (LLAMA_MOE_STREAM_FILE=0: off, 1: on). Unset: on for Qwen4 on Windows, where store mode does not exist and a prompt
    // otherwise takes page faults (3060 Ti, 16 GB of RAM: 1k tokens 48 s, 22k 97 s)
    bool stream_file_ok() const {
        const char * e = getenv("LLAMA_MOE_STREAM_FILE");
#ifdef _WIN32
        const bool def = arch_q4;
#else
        const bool def = false;
#endif
        if ((e ? atoi(e) == 0 : !def) || arena_store || devices.size() != 1 || stream_mapped_ok()) {
            return false;
        }
        llama_mapped_reader rd;
        for (const layer & l : layers) {
            for (const ggml_tensor * t : l.experts) {
                int f; uint64_t o;
                if (!rd.find(t->data, ggml_nbytes(t), f, o)) {
                    return false;
                }
            }
        }
        return true;
    }
    bool stream_reads_ok() const {
        const char * e = getenv("LLAMA_MOE_STREAM_READ");
        if ((e && atoi(e) == 0) || !arena_store || !arena || fill_all) {
            return false;
        }
        if (e) {
            return true;
        }
        size_t n_all = 0;
        for (const auto & pl : arena->parts) {
            n_all += pl.empty() ? 0 : (size_t) arena->n_expert;
        }
        return n_all > 0 && (double) arena->n_slots >= 0.6*(double) n_all;
    }

    bool stream_file_range(const ggml_tensor * w, int64_t e, int64_t n, int & fd, uint64_t & a0, size_t & len, size_t & skip) const {
        if (!arena_store || !arena) {
            return false;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return false;
        }
        const int32_t il = it->second.il;
        const layer & l = layers[il];
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            if (l.experts[ip] != w) {
                continue;
            }
            if (il >= (int32_t) arena->parts.size() || ip >= arena->parts[il].size() || arena->parts[il][ip].fd < 0) {
                return false;
            }
            const auto & p = arena->parts[il][ip];
            const uint64_t al = arena->align;
            const uint64_t a  = p.off + (uint64_t) e*p.nb2;
            a0   = a & ~(al - 1);
            len  = (size_t) (GGML_PAD(a + (uint64_t) n*p.nb2, al) - a0);
            skip = (size_t) (a - a0);
            fd   = p.fd;
            return true;
        }
        return false;
    }

    int64_t stream_prefetch(const ggml_tensor * w, bool fresh) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        std::vector<bool> all((size_t) w->ne[2], true);
        prefill_arena(w, all, fresh);
        return pf_arena_us;
    }

    bool experts_resident() const {
        if (arena_store) {
            return fill_all;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fdev = reg ? (void * (*)(const void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_ptr_device") : nullptr;
        if (fdev == nullptr) {
            return false;
        }
        for (const layer & l : layers) {
            for (const ggml_tensor * t : l.experts) {
                if (fdev(t->data) == nullptr) {
                    return false;
                }
            }
        }
        return true;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, int64_t e0, const void ** src_out = nullptr) {
        hot_busy_us.store(ggml_time_us(), std::memory_order_relaxed);
        if (la_backend) {
            la_wait_idle();
            std::lock_guard<std::mutex> lock(mtx);
            la_join(backend);
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        if (src_out != nullptr) {
            // the caller copies them (one gather kernel for the whole range)
            *src_out = (const uint8_t *) bank->data + (size_t) slots[e]*bank->nb[2];
            stats_copy.hits  += n;
            stats_copy.bytes += (size_t) n*bank->nb[2];
            return n;
        }
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  (e - e0)*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        group & g = groups[l.ig];
        if (la_backend) {
            la_wait_idle();
        }
        std::lock_guard<std::mutex> lock(mtx);

        // LLAMA_MTP_SHARE_CACHE: an MTP draft context's graph runs on its own backend object for the same device. Order the
        // lookup's copies after the draft's queued work and before its next kernels by waiting on both streams (prototype)
        ggml_backend_t foreign = nullptr;
        if (backend != devices[g.id].backend) {
            GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(devices[g.id].backend));
            ggml_backend_synchronize(backend);
            foreign = backend;
            backend = devices[g.id].backend;
        }
        stats_tick();

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        const bool ok = copy_layer(backend, src, dst, il, sel);
        // single-split layer (hot_slots): this cold lookup also does its hot layer's, whose slots the hot pass reads from the
        // device in this split (no split, launch or host weight copy of its own)
        if (il < n_model_layers && il + n_model_layers < (int32_t) layers.size() && layers[il].hm) {
            layer & c = layers[il + n_model_layers];
            if (c.hm && one_split(il + n_model_layers)) {
                if (!c.pre_ok) {
                    GGML_ABORT("layer %d: a single-split layer's cold lookup did not read its hot layer's ids", il);
                }
                copy_layer(backend, c.slot_map, c.hm_dev, il + n_model_layers, nullptr);
                n_onesplit++;
            }
        }
        if (foreign != nullptr) {
            ggml_backend_synchronize(backend);
        }
        return ok;
    }

    // whether the hot pass of hot cache layer il reads its slots from hm_dev (LLAMA_MOE_ONESPLIT, default 1; with host masks)
    bool one_split(int32_t il) const {
        static const bool on = !getenv("LLAMA_MOE_ONESPLIT") || atoi(getenv("LLAMA_MOE_ONESPLIT")) != 0;
        return on && merge_on && !(arena && arena_excl) && il >= n_model_layers && il < (int32_t) layers.size() &&
            layers[il].hm_dev != nullptr && layers[il].hm_dev->data != nullptr;
    }

    // cold layer il's hot pass is single split with the hot ids from hot_of (the graph computes none: hot_slots)
    bool os_hot(int32_t il) const {
        const int32_t ih = il + n_model_layers;
        return il >= 0 && il < n_model_layers && ih < (int32_t) layers.size() && layers[il].hm && layers[ih].hm && one_split(ih) &&
            il < (int32_t) hot_of.size() && !hot_of[il].empty();
    }

    // a layer's lookup after the read back of the selected experts sel (nullptr: a single-split hot layer, from its cold lookup)
    bool copy_layer(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, int32_t il, const ggml_tensor * sel) {
        const layer & l = layers[il];
        group & g = groups[l.ig];
        const int64_t n_sel = sel ? ggml_nelements(sel) : n_expert_used;

        // FP4 hot set: a split layer's hot pass reads back inputs that were ready before its cold pass ran, so its lookup can
        // come while the cold pass's CPU job still runs on the shared state (read backs, pair lists, scratch): wait for it.
        // Other layers' lookups read back what the previous layer's output (its CPU job included) produced: never waits.
        // merged lookup (LLAMA_MOE_MERGE): the cold lookup of this ubatch read this hot layer's ids, input and weights with its
        // own, so there is nothing to wait for: the GPU goes on with the cold pass while this plans the hot one
        layer & lh = layers[il];
        const bool pre = lh.pre_ok && lh.pre_ids.size() == (size_t) n_sel;
        lh.pre_ok = false;
        // host masks, a hot layer: the lookup reads the pair index, its ids are the hot ranks (n_hot: a cold pair)
        const bool hm = lh.hm && n_sel == n_expert_used;
        const ggml_tensor * rsel = hm && lh.mg_ids != nullptr && ggml_nelements(lh.mg_ids) == n_sel ? lh.mg_ids : sel;
        if (sel == nullptr && !pre) {
            GGML_ABORT("layer %d: a single-split hot lookup without its ids", il);
        }
        if (has_hot && hybrid && !pre) {
            wait_cpu();
        }

        // read back into pinned memory: a read back into pageable memory is a slow staged copy
        GGML_ASSERT(n_sel <= ggml_nelements(rb_ids));
        // hybrid mode: also read the expert input and the router weights, the CPU computes the missed experts that are not uploaded
        const bool hyb = hybrid && lh.x_dev != nullptr;
        // the hot layer of this cold layer, when its lookup is merged into this one (same token count, a hybrid hot layer whose
        // input is this layer's, computed before this lookup)
        layer * lm = nullptr;
        bool lm_os = false; // single split: the hot ids from the selected experts (hot_of), its input and weights are this layer's
        // (the modes that need the hot lookup's own sync stay unmerged: lookahead, doorbell, late pass, shadow, GPU fetch,
        // an exclusive arena's copy-backs)
        if (merge_on && has_hot && il < n_model_layers && il + n_model_layers < (int32_t) layers.size() && !la_backend && !doorbell &&
                late_k == 0 && !shadow && !fetch && !(arena && arena_excl)) {
            layer & c = layers[il + n_model_layers];
            const bool mh = hybrid && c.x_dev != nullptr;
            if (os_hot(il) && hyb && mh && c.x_dev == lh.x_dev && c.w_dev == lh.w_dev) {
                lm = &c;
                lm_os = true;
            } else if (c.ig >= 0 && c.mg_ids != nullptr && ggml_nelements(c.mg_ids) == n_sel && ggml_is_contiguous(c.mg_ids) &&
                    mh == hyb && (!mh || (c.x_dev == lh.x_dev && ggml_nelements(c.w_dev) == ggml_nelements(c.mg_ids) &&
                    ggml_is_contiguous(c.w_dev)))) {
                lm = &c;
            }
        }
        if (!pre) {
            // LLAMA_MOE_RB_PACK (default 1): one backend kernel writes all the read backs into the pinned buffers instead
            // of one D2H copy each (CUDA/HIP: ggml_backend_get_tensors_packed); 0: the copies
            typedef bool (*get_packed_t)(ggml_backend_t, int, const ggml_tensor * const *, void * const *, const size_t *);
            static const bool rb_pack = getenv("LLAMA_MOE_RB_PACK") == nullptr || atoi(getenv("LLAMA_MOE_RB_PACK")) != 0;
            static get_packed_t get_packed = nullptr;
            static bool get_packed_init = false;
            if (rb_pack && !get_packed_init) {
                get_packed_init = true;
                ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                get_packed = reg ? (get_packed_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_tensors_packed") : nullptr;
                LLAMA_LOG_INFO("%s: packed routing read back: %s\n", __func__, get_packed ? "on" : "not supported by the backend");
            }
            const ggml_tensor * rb_src[6]; void * rb_dst[6]; size_t rb_n[6]; int n_rb = 0;
            rb_src[n_rb] = rsel; rb_dst[n_rb] = rb_ids->data; rb_n[n_rb++] = ggml_nbytes(rsel);
            if (lm != nullptr && !lm_os) {
                rb_src[n_rb] = lm->mg_ids; rb_dst[n_rb] = rb_ids2->data; rb_n[n_rb++] = ggml_nbytes(lm->mg_ids);
                if (hyb) {
                    rb_src[n_rb] = lm->w_dev; rb_dst[n_rb] = rb_w2->data; rb_n[n_rb++] = ggml_nbytes(lm->w_dev);
                }
            }
            if (hyb) {
                GGML_ASSERT(ggml_nelements(lh.w_dev) == n_sel);
                GGML_ASSERT(ggml_nelements(lh.x_dev) <= ggml_nelements(rb_x) && ggml_nelements(lh.w_dev) <= ggml_nelements(rb_w));
                rb_src[n_rb] = lh.x_dev; rb_dst[n_rb] = rb_x->data; rb_n[n_rb++] = ggml_nbytes(lh.x_dev);
                rb_src[n_rb] = lh.w_dev; rb_dst[n_rb] = rb_w->data; rb_n[n_rb++] = ggml_nbytes(lh.w_dev);
                if (la_pred_on && lh.la_pred != nullptr) {
                    GGML_ASSERT(ggml_nelements(lh.la_pred) <= ggml_nelements(rb_la));
                    rb_src[n_rb] = lh.la_pred; rb_dst[n_rb] = rb_la->data; rb_n[n_rb++] = ggml_nbytes(lh.la_pred);
                }
            }
            if (!(get_packed && get_packed(backend, n_rb, rb_src, rb_dst, rb_n))) {
                for (int i = 0; i < n_rb; ++i) {
                    ggml_backend_tensor_get_async(backend, rb_src[i], rb_dst[i], 0, rb_n[i]);
                }
            }
        }
        // LLAMA_MOE_LOOKA_ALL: the prediction of a decode ubatch without the CPU path
        const bool la_off = !pre && !hyb && la_all && la_backend && lh.la_pred != nullptr && ggml_nelements(lh.la_pred) <= ggml_nelements(rb_la);
        if (la_off) {
            ggml_backend_tensor_get_async(backend, lh.la_pred, rb_la->data, 0, ggml_nbytes(lh.la_pred));
        }
        const int64_t ts0 = ggml_time_us();
        if (!pre) {
            if (guest && hyb && flag_mode) {
                pool_help();
            }
            ggml_backend_synchronize(backend);
            wb_sync(gpu_only_arena(hyb) ? backend : nullptr);
        }
        const int64_t ts1 = ggml_time_us();
        fq_flush(backend, false);
        if (pre) {
            ids.swap(lh.pre_ids);
            n_merged++;
        } else {
            ids.assign((const int32_t *) rb_ids->data, (const int32_t *) rb_ids->data + ggml_nelements(rsel));
            if (hyb) {
                // the worker is idle (wait_cpu below) or computes another layer
                lh.x.assign((const float *) rb_x->data, (const float *) rb_x->data + ggml_nelements(lh.x_dev));
                lh.w.assign((const float *) rb_w->data, (const float *) rb_w->data + ggml_nelements(lh.w_dev));
            }
            if (lm != nullptr && lm_os) {
                const std::vector<int32_t> & ho = hot_of[il];
                lm->pre_ids.resize(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    lm->pre_ids[i] = ids[i] >= 0 && ids[i] < (int32_t) ho.size() ? ho[ids[i]] : (int32_t) ho.size();
                }
                lm->x = lh.x;
                lm->w = lh.w;
                lm->pre_ok = true;
            } else if (lm != nullptr) {
                // the hot layer's, for its lookup later in this graph (the worker never computes it before that lookup)
                lm->pre_ids.assign((const int32_t *) rb_ids2->data, (const int32_t *) rb_ids2->data + ggml_nelements(lm->mg_ids));
                if (hyb) {
                    lm->x = lh.x;
                    lm->w.assign((const float *) rb_w2->data, (const float *) rb_w2->data + ggml_nelements(lm->w_dev));
                }
                lm->pre_ok = true;
            }
        }

        if (hybrid_auto && !shadow) {
            gate_step(il, (int64_t) ids.size()/n_expert_used, hyb, ts1);
        }
        route_trace(il, ids, n_expert_used);

        if (hyb && flag_mode) {
            // the GPU's wait for the CPU in the previous ubatch of this layer (the sync above waited for it)
            volatile uint32_t * f = (volatile uint32_t *) lh.flag->data;
            const double wait_us = f[2]/1000.0;
            t_flag_wait_us += wait_us;
            n_flag_waits++;
            if (hybrid_auto && !shadow) {
                // no wait: the CPU was done before the GPU needed it, by an unknown margin
                share_update(wait_us, wait_us < 2.0 ? 10.0 : 0.0);
            }
            f[2] = 0;
            n_flag_timeouts = std::max<size_t>(n_flag_timeouts, f[3]);
            flag_timeouts_check(il);
        }

        size_t n_hit = 0;
        if (la_backend) {
            // the layer reads a slot that is still being written
            const int32_t * smj = g.lru.slot_map[il];
            la_join_if(backend, l.ig, [&](auto use) { for (int32_t e : ids) use(smj[e]); });
            // prefetched experts used for the first time
            const int32_t * sm = g.lru.slot_map[il];
            for (int32_t e : ids) {
                if (sm[e] >= 0 && la_mark[l.ig][sm[e]] == il*g.lru.n_expert + e + 1) {
                    la_mark[l.ig][sm[e]] = 0;
                    n_la_useful++;
                }
            }
        }
        if (hyb) {
            // a shadow pass uploads nothing (share 0): the VRAM cache stays as the real pass left it
            // FP4 hot set: the hot pass computes the excluded experts (neither uploaded nor computed by the CPU here)
            const std::vector<int32_t> & pk = kept_ids(il, ids);
            for (int32_t e : pk) {
                if (e < 0 || e >= g.lru.n_expert) {
                    std::string d;
                    for (int32_t v : ids) d += std::to_string(v) + " ";
                    GGML_ABORT("layer %d (hm %d, pre %d, excl %zu, n_expert %d): id %d out of range; ids %s", il, (int) hm, (int) pre,
                        il < (int32_t) excl.size() ? excl[il].size() : (size_t) 0, g.lru.n_expert, e, d.c_str());
                }
            }
            if (ea_on && !(arena && (arena_store || arena_excl)) && ea_spare[l.ig] < 0) {
                // the spare: slot 0 (prompt-time lending takes the top of the group), emptied and out of the LRU list
                moe_cache_lru & L = g.lru;
                const int32_t k0 = L.key_of[0];
                if (k0 >= 0) {
                    L.slot_map[k0 / L.n_expert][k0 % L.n_expert] = -1;
                    L.key_of[0] = -1;
                }
                L.unlink(0);
                ea_spare[l.ig] = 0;
            }
            const bool ip_on = inplace_n > 0 && !shadow && (int64_t) ids.size() <= inplace_max*n_expert_used;
            // lend_out: a draft's catch-up between a long prompt's passes, while the prompt still has the slots' memory (an MTP layer in the
            // target's cache): no uploads, its misses are the CPU's. An upload went to unmapped memory: crash at 16-24 GB of RAM
            g.lru.plan_hybrid(il, pk.data(), pk.size(), shadow || lend_out ? 0.0 : (ip_on && inplace_share >= 0.0 ? inplace_share : cur_share()),
                fills, lh.cpu_experts, n_hit, n_expert_used, tail_rank, &tail_skipped);
            n_tail_skip += tail_skipped.size();
            ip_experts.clear();
            if (ip_on && !lh.cpu_experts.empty()) {
                // the most-routed CPU experts (token count, then the best rank) go to the GPU, read in place
                ip_cnt.assign(lh.cpu_experts.size(), 0);
                for (size_t i = 0; i < pk.size(); ++i) {
                    for (size_t j = 0; j < lh.cpu_experts.size(); ++j) {
                        if (lh.cpu_experts[j] == pk[i]) {
                            ip_cnt[j] += 64 - (int32_t) (i % n_expert_used);
                            break;
                        }
                    }
                }
                std::vector<size_t> ord(lh.cpu_experts.size());
                for (size_t j = 0; j < ord.size(); ++j) ord[j] = j;
                std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return ip_cnt[a] > ip_cnt[b]; });
                const size_t n = std::min<size_t>(inplace_n, ord.size());
                std::vector<uint8_t> take(ord.size(), 0);
                for (size_t j = 0; j < n; ++j) {
                    take[ord[j]] = 1;
                    ip_experts.push_back(lh.cpu_experts[ord[j]]);
                }
                size_t w = 0;
                for (size_t j = 0; j < lh.cpu_experts.size(); ++j) {
                    if (!take[j]) lh.cpu_experts[w++] = lh.cpu_experts[j];
                }
                lh.cpu_experts.resize(w);
                n_inplace += ip_experts.size();
                n_inplace_calls++;
            }
            if (shadow) {
                // the missed experts still on the SSD are left out like skipped ones, and read for the real pass
                // LLAMA_MOE_SHADOW_TOPR=r: the RAM-resident ones too unless some token ranks them in its top r (less CPU work)
                static const int topr = getenv("LLAMA_MOE_SHADOW_TOPR") ? atoi(getenv("LLAMA_MOE_SHADOW_TOPR")) : 0;
                auto top_r = [&](int32_t e) {
                    for (size_t i = 0; i < ids.size(); ++i) {
                        if (ids[i] == e && (int) (i % n_expert_used) < topr) {
                            return true;
                        }
                    }
                    return false;
                };
                shadow_drop.clear();
                size_t n_cut = 0;
                lh.cpu_experts.erase(std::remove_if(lh.cpu_experts.begin(), lh.cpu_experts.end(), [&](int32_t e) {
                    if (expert_resident(l, e)) {
                        if (topr <= 0 || top_r(e)) {
                            return false;
                        }
                        tail_skipped.push_back(e);
                        n_cut++;
                        return true;
                    }
                    shadow_drop.push_back(e);
                    return true;
                }), lh.cpu_experts.end());
                n_shadow_kept    += lh.cpu_experts.size();
                n_shadow_dropped += shadow_drop.size();
                n_shadow_cut     += n_cut;
                tail_skipped.insert(tail_skipped.end(), shadow_drop.begin(), shadow_drop.end());
                if (!shadow_drop.empty()) {
                    arena->ensure(il, shadow_drop.data(), shadow_drop.size());
                }
            }
        } else if (lend_out) {
            GGML_ABORT("layer %d: its experts have no CPU path and the MoE cache's slots are lent to a prompt", il);
        } else if (const std::vector<int32_t> & pk = kept_ids(il, ids); !g.lru.plan(il, pk.data(), pk.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        size_t ea_used_now = 0;
        if (ea_on) {
            int st = ea_st.load(std::memory_order_acquire);
            if (st == 1) {
                int exp = 1;
                if (ea_st.compare_exchange_strong(exp, 0, std::memory_order_acq_rel)) {
                    n_ea_late += ea_tl == il; // the job ended before the request (or no job ran): no copy
                    st = 0;
                } else {
                    st = exp;
                }
            }
            while (st == 2) {
                st = ea_st.load(std::memory_order_acquire);
            }
            if (st == 3) {
                if (ea_tl == il && hyb && !shadow && !(arena && (arena_store || arena_excl)) && ea_spare[l.ig] >= 0) {
                    bool used = false;
                    for (size_t i = 0; i < fills.size(); ++i) {
                        if (fills[i].expert != ea_e || fills[i].transient) {
                            continue;
                        }
                        // the fill takes the spare (already holding the expert); its slot becomes the spare
                        moe_cache_lru & L = g.lru;
                        const int32_t s = fills[i].slot, ss = ea_spare[l.ig];
                        L.key_of[ss] = L.key_of[s];
                        L.key_of[s]  = -1;
                        L.slot_map[il][ea_e] = ss;
                        const int32_t pv = L.prev[s], nx = L.next[s];
                        L.prev[ss] = pv;
                        L.next[ss] = nx;
                        if (pv >= 0) L.next[pv] = ss; else L.head = ss;
                        if (nx >= 0) L.prev[nx] = ss; else L.tail = ss;
                        L.prev[s] = L.next[s] = -1;
                        ea_spare[l.ig] = s;
                        fills.erase(fills.begin() + (std::ptrdiff_t) i);
                        ggml_backend_event_wait(backend, ea_ev);
                        n_ea_used++;
                        ea_used_now++;
                        used = true;
                        break;
                    }
                    if (!used && std::find(lh.cpu_experts.begin(), lh.cpu_experts.end(), ea_e) != lh.cpu_experts.end()) {
                        n_ea_routed_cpu++; // routed, but the plan gave it to the CPU
                    }
                }
                ea_st.store(0, std::memory_order_release);
            }
        }
        const int64_t tu0 = ggml_time_us();
        if (willneed) {
            willneed_experts(l.experts, fills, hyb ? lh.cpu_experts : std::vector<int32_t>());
        }
        if (fault_auto) {
            fault_check();
        }
        if (arena && !shadow && (!fault_auto || fault_on) && hyb && ids.size() <= (size_t) 8*n_expert_used) {
            arena_need.assign(lh.cpu_experts.begin(), lh.cpu_experts.end());
            for (const moe_cache_lru::fill & f : fills) {
                arena_need.push_back(f.expert);
            }
            // the next layer's predicted experts that are not in VRAM, best rank first over the tokens, at most fault_pred
            arena_pred.clear();
            if (fault_pred > 0 && (arena->no_wait || arena_pred_on) && la_pred_on && lh.la_pred != nullptr && il + 1 < (int32_t) layers.size() && layers[il + 1].ig == l.ig) {
                const int32_t * sm = g.lru.slot_map[il + 1];
                const int32_t * pr = (const int32_t *) rb_la->data;
                const int64_t k = lh.la_pred->ne[0], nt = ggml_nelements(lh.la_pred)/k;
                for (int64_t r = 0; r < k && (int) arena_pred.size() < fault_pred; ++r) {
                    for (int64_t t = 0; t < nt && (int) arena_pred.size() < fault_pred; ++t) {
                        const int32_t e = pr[t*k + r];
                        if (e >= 0 && e < g.lru.n_expert && sm[e] < 0 && std::find(arena_pred.begin(), arena_pred.end(), e) == arena_pred.end()) {
                            arena_pred.push_back(e);
                        }
                    }
                }
            }
            arena->ensure(il, arena_need.data(), arena_need.size(), il + 1, arena_pred.data(), arena_pred.size());
            static const bool demote = getenv("LLAMA_MOE_ARENA_DEMOTE") && atoi(getenv("LLAMA_MOE_ARENA_DEMOTE")) != 0;
            if (arena_store && demote) {
                // the fills are the tail of arena_need
                const size_t nc = lh.cpu_experts.size();
                arena->demote(il, arena_need.data() + nc, arena_need.size() - nc);
            }
        }

        const int64_t tu1 = ggml_time_us();
        // late pass: every upload goes to the second stream unless a token would need more than late_k late slots (those stay
        // early: uploaded before the first pass as before); the late ones read the zero slot in the first pass
        const bool late_on = late_k > 0 && hyb && !shadow && ids.size() <= (size_t) 8*n_expert_used && lh.l_slots != nullptr && lh.late_graph;
        fills_late.clear();
        if (late_on) {
            late_split(lh, g, (int32_t *) lh.l_slots_pin->data, (float *) lh.l_w_pin->data);
        }
        if (hyb) {
            // the experts computed by the CPU read the zero slot on the device, so they add nothing there
            const int32_t * map = (const int32_t *) src->data;
            std::copy(map, map + lh.map_dev.size(), lh.map_dev.begin());
            for (int32_t e : lh.cpu_experts) {
                lh.map_dev[e] = g.n_slots;
            }
            for (const auto & f : fills_late) {
                lh.map_dev[f.expert] = g.n_slots;
            }
            for (int32_t e : tail_skipped) {
                lh.map_dev[e] = g.n_slots;
            }
            for (int32_t e : ip_experts) {
                lh.map_dev[e] = -(e + 1);
            }
            lh.ids = ids;
            // merged lookup: the hot job is queued behind the cold one (no wait; no pre-read or after-upload wait on split layers)
            const bool queue = pre && !cpu_after_up && !(preread && lh.la_pred != nullptr);
            if (!queue) {
                wait_cpu();
            }
            lh.pf_job = false;
            if (preread && lh.la_pred != nullptr && il + 1 < (int32_t) layers.size() && layers[il + 1].ig == l.ig) {
                // the previous pre-read may still read the list
                pr_stop.store(true, std::memory_order_release);
                LC_SPIN_WHILE(pr_running.load(std::memory_order_acquire));
                pr_stop.store(false, std::memory_order_relaxed);
                const layer & ln = layers[il + 1];
                const int32_t * sm = g.lru.slot_map[il + 1];
                const int32_t * pr = (const int32_t *) rb_la->data;
                const int64_t np = ggml_nelements(lh.la_pred);
                pr_chunks.clear();
                std::vector<int32_t> seen;
                for (int64_t i = 0; i < np; ++i) {
                    const int32_t e = pr[i];
                    if (e < 0 || e >= g.lru.n_expert || sm[e] >= 0 || std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
                    seen.push_back(e);
                    for (const ggml_tensor * w : ln.experts) {
                        const uint8_t * p = (const uint8_t *) w->data + e*w->nb[2];
                        for (size_t o = 0; o < w->nb[2]; o += 65536) {
                            pr_chunks.push_back({ p + o, std::min<size_t>(65536, w->nb[2] - o) });
                        }
                    }
                }
                n_pr_experts += seen.size();
                pr_ready.store(!pr_chunks.empty(), std::memory_order_relaxed);
            }
            lh.t_start = ggml_time_us();
            // LLAMA_MOE_CPU_AFTER_UP: the job waits for this call's uploads (below), so they do not share RAM bandwidth with it
            lh.up_wait = cpu_after_up && !lh.cpu_experts.empty() && !fills.empty();
            if (queue) {
                std::lock_guard<std::mutex> lk(job_mtx);
                if (!job_done.load(std::memory_order_acquire)) {
                    job_next = il;
                    n_queued++;
                } else {
                    job_done.store(false, std::memory_order_relaxed);
                    job_layer.store(il, std::memory_order_release);
                }
            } else {
                up_state.store(0, std::memory_order_relaxed);
                job_done.store(false, std::memory_order_relaxed);
                job_layer.store(il, std::memory_order_release);
            }
        }

        // a refilled slot that is still being written
        if (la_backend) {
            la_join_if(backend, l.ig, [&](auto use) { for (const auto & f : fills) use(f.slot); });
        }
        const int64_t tu2 = ggml_time_us();
#ifdef __linux__
        if (up_probe && hyb) {
            static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
            std::vector<unsigned char> vec;
            for (const ggml_tensor * w : l.experts) {
                for (const auto & f : fills) {
                    const uintptr_t b = ((uintptr_t) w->data + f.expert*w->nb[2]) & ~(page - 1);
                    const uintptr_t e = (uintptr_t) w->data + (f.expert + 1)*w->nb[2];
                    const size_t np = (e - b + page - 1)/page;
                    vec.resize(np);
                    if (mincore((void *) b, np*page, vec.data()) == 0) {
                        up_pages += np;
                        for (unsigned char c : vec) {
                            up_pages_out += !(c & 1);
                        }
                    }
                }
            }
        }
#endif
        const int64_t tu3 = ggml_time_us();
        // exclusive arena: the VRAM victims are copied back into the arena first, on this stream, so each reads its slot
        // before the uploads below overwrite it (plus the pad the prompt copies read past an expert: the next slot's start)
        const bool excl_on = arena && arena_excl && hyb && !shadow && !late_on && !la_backend && !doorbell &&
            ids.size() <= (size_t) 8*n_expert_used;
        if (excl_verify && arena) {
            if (wb_ev_mode && wb_backend) {
                ggml_backend_synchronize(wb_backend); // checking only: the copy-backs are otherwise waited for on the GPU
            }
            // the sync at the top of this call finished the previous call's copies
            for (const auto & le : wb_last) {
                arena->verify(le.first, le.second);
            }
            wb_last.clear();
        }
        if (excl_on) {
            uint8_t * dst[16];
            GGML_ASSERT(l.experts.size() <= 16);
            for (const auto & f : fills) {
                if (f.victim < 0) {
                    continue;
                }
                const int32_t vl = f.victim / g.lru.n_expert, ve = f.victim % g.lru.n_expert;
                if (layers[vl].experts.size() != l.experts.size() || !arena->claim_wb(vl, ve, dst)) {
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    const size_t es  = layers[vl].experts[ip]->nb[2];
                    const size_t off = (size_t) f.slot*es;
                    const size_t nb  = std::min(es + moe_arena::pad_after, ggml_nbytes(bank) - off);
                    ggml_backend_tensor_get_async(backend, bank, dst[ip], off, nb);
                    wb_bytes += nb;
                }
                if (excl_verify) {
                    wb_last.push_back({ vl, ve });
                }
            }
        }
        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together.
        // LLAMA_MOE_UPLOAD_ORDER=1 (hybrid decode): the pieces whose pages are all in RAM (mincore) first, the rest after,
        // so the reads still in flight for those have time to land (the pageable copy waits on each missing page)
        size_t bytes = 0;
        // LLAMA_MOE_CPU_READY_FIRST=1 in store mode: the same with the arena, the experts whose reads still run go second
        const bool order_arena = ready_first && arena && arena_store && hyb && ids.size() <= (size_t) 8*n_expert_used;
        const bool order = (up_order || order_arena) && hyb && ids.size() <= (size_t) 8*n_expert_used;
        // the pieces left for the second pass, decided once (a piece can land in RAM between the passes)
        up_late.assign(order ? l.experts.size()*fills.size() : 0, 0);
        if (fk_mode < 0) {
            fk_mode = 0;
            const char * e = getenv("LLAMA_MOE_FETCHK");
            if (e && atoi(e) > 0) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                fk_fn = reg ? (fk_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_fetch_blobs") : nullptr;
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
                fk_nmax = (int) layers[il].experts[0]->ne[2];
                const size_t per_call = (size_t) FK_TENS*(16 + 2*(size_t) fk_nmax*sizeof(unsigned long long));
                if (fk_fn && hbt) {
                    fk_buf.reset(ggml_backend_buft_alloc_buffer(hbt, (size_t) FK_RING*per_call + 64));
                }
                if (fk_buf) {
                    fk_base = (uint8_t *) ggml_backend_buffer_get_base(fk_buf.get());
                    fk_mode = 1;
                }
                LLAMA_LOG_INFO("%s: LLAMA_MOE_FETCHK: %s (Strata's fetch_blobs kernel copies the hybrid uploads)\n", __func__, fk_mode ? "on" : "unavailable, off");
            }
        }
        const bool fk_on = fk_mode == 1 && !order && !fills.empty() && (int) fills.size() <= fk_nmax && l.experts.size() <= (size_t) FK_TENS;
        uint8_t * fk_call = nullptr;
        if (fk_on) {
            const size_t per_call = (size_t) FK_TENS*(16 + 2*(size_t) fk_nmax*sizeof(unsigned long long));
            fk_call = fk_base + (size_t) fk_slot*per_call;
            fk_slot = (fk_slot + 1) % FK_RING;
            n_fk_calls++;
        }
        for (int pass = 0; pass < (order ? 2 : 1); ++pass)
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool fk_use = fk_on && expert_size % 16 == 0;
            int32_t            * fk_cnt = nullptr;
            unsigned long long * fk_src = nullptr, * fk_dst = nullptr;
            int32_t fk_n = 0;
            if (fk_use) {
                uint8_t * b = fk_call + ip*(16 + 2*(size_t) fk_nmax*sizeof(unsigned long long));
                fk_cnt = (int32_t *) b;
                fk_src = (unsigned long long *) (b + 16);
                fk_dst = fk_src + fk_nmax;
            }
            for (size_t i = 0; i < fills.size();) {
                if (order_arena) {
                    uint8_t & late = up_late[ip*fills.size() + i];
                    if (pass == 0 && arena->get(il, (int32_t) ip, fills[i].expert) != nullptr && !arena->ready(il, fills[i].expert)) {
                        late = 1;
                        n_up_late++;
                    }
                    if (late != (pass == 1)) {
                        i++;
                        continue;
                    }
                }
                const uint8_t * p = arena ? arena->get_ready(il, (int32_t) ip, fills[i].expert) : nullptr;
                size_t n = 1;
                while (p == nullptr && i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n &&
                       (arena == nullptr || arena->get(il, (int32_t) ip, fills[i + n].expert) == nullptr)) {
                    n++;
                }
#ifdef __linux__
                if (order) {
                    uint8_t & late = up_late[ip*fills.size() + i];
                    if (pass == 0 && p == nullptr && !pages_resident((const uint8_t *) w->data + fills[i].expert*expert_size, n*expert_size)) {
                        late = 1;
                        n_up_late++;
                    }
                    if (late != (pass == 1)) {
                        i += n;
                        continue;
                    }
                }
#endif
                if (fk_use && p == nullptr) {
                    for (size_t j = 0; j < n; ++j) {
                        fk_src[fk_n] = (unsigned long long) ((const uint8_t *) w->data + (fills[i].expert + j)*expert_size);
                        fk_dst[fk_n] = (unsigned long long) ((uint8_t *) bank->data + (fills[i].slot + j)*expert_size);
                        fk_n++;
                    }
                } else
                ggml_backend_tensor_set_async(backend, bank, p ? p : (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
#ifdef __linux__
                if (cold_on && p == nullptr && ids.size() <= (size_t) 8*n_expert_used) {
                    // the whole pages inside the experts: a page shared with a neighbour stays as it is
                    static const uintptr_t page = (uintptr_t) sysconf(_SC_PAGE_SIZE);
                    const uintptr_t b = ((uintptr_t) w->data + fills[i].expert*expert_size + page - 1) & ~(page - 1);
                    const uintptr_t e = ((uintptr_t) w->data + (fills[i].expert + n)*expert_size) & ~(page - 1);
                    if (e > b) {
                        madvise((void *) b, e - b, MADV_COLD);
                        n_cold += n;
                    }
                }
#endif
                bytes += n*expert_size;
                i += n;
            }
            if (fk_use && fk_n > 0) {
                *fk_cnt = fk_n;
                fk_fn(backend, fk_src, fk_cnt, nullptr, expert_size, fk_dst);
                n_fk_blobs += fk_n;
            }
        }
        if (excl_on) {
            // uploaded: they leave the arena (the uploads read them before the next layer call's sync)
            for (const auto & f : fills) {
                if (!f.transient) {   // a transient upload keeps its RAM copy (it leaves VRAM after this call)
                    arena->release(il, f.expert);
                }
            }
        }
        if (excl_on && wb_backend && g.lru.freq_ld == 0.0) {
            // early copy-back of the next victims (see wb_backend), as many as this call uploaded
            if (wb_ev_mode) {
                // after this call's uploads, so the two directions do not share the host RAM bandwidth
                ggml_backend_event_record(wbup_ev, backend);
                ggml_backend_event_wait(wb_backend, wbup_ev);
            }
            const size_t want = std::max<size_t>(fills.size(), 1);
            size_t n_q = 0;
            uint8_t * dst[16];
            int32_t s = g.lru.head;
            for (size_t step = 0; s >= 0 && step < 2*want + 4 && n_q < want; ++step, s = g.lru.next[s]) {
                const int32_t k = g.lru.key_of[s];
                if (k < 0) {
                    continue;
                }
                const int32_t vl = k / g.lru.n_expert, ve = k % g.lru.n_expert;
                if (vl == il || layers[vl].experts.size() != l.experts.size() || arena->get(vl, 0, ve) != nullptr || !arena->claim_wb(vl, ve, dst)) {
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    const size_t es  = layers[vl].experts[ip]->nb[2];
                    const size_t off = (size_t) s*es;
                    const size_t nb  = std::min(es + moe_arena::pad_after, ggml_nbytes(bank) - off);
                    ggml_backend_tensor_get_async(wb_backend, bank, dst[ip], off, nb);
                    wb_early_bytes += nb;
                }
                if (excl_verify) {
                    wb_last.push_back({ vl, ve });
                }
                n_q++;
                n_wb_early++;
            }
            if (wb_ev_mode) {
                ggml_backend_event_record(wb_ev, wb_backend);
            }
        }
        if (late_on) {
            // the compute stream's small uploads (slot map, late slots and weights) go first: on the same copy engine they
            // would otherwise queue behind the late experts and the first pass would wait for them (no overlap)
            const int64_t n_tok = (int64_t) ids.size()/n_expert_used;
            ggml_backend_tensor_set_async(backend, lh.l_slots, lh.l_slots_pin->data, 0, n_tok*late_k*sizeof(int32_t));
            ggml_backend_tensor_set_async(backend, lh.l_w,     lh.l_w_pin->data,     0, n_tok*late_k*sizeof(float));
            std::copy(lh.map_dev.begin(), lh.map_dev.end(), (int32_t *) lh.map_pin->data);
            ggml_backend_tensor_set_async(backend, dst, lh.map_pin->data, 0, ggml_nbytes(dst));
            bytes += late_copy(il, lh, g);
        }
        if (ea_on && hyb && !shadow && !(arena && (arena_store || arena_excl)) && ids.size() <= (size_t) 8*n_expert_used && lh.la_pred != nullptr &&
                il + 1 < (int32_t) layers.size() && layers[il + 1].ig == l.ig && la_gi[il + 1] != nullptr && ea_spare[l.ig] >= 0 &&
                ea_st.load(std::memory_order_acquire) == 0) {
            // the next layer's most predicted uncached expert: tokens predicting it (each token's top la_k), then the best rank
            const int32_t * sm = g.lru.slot_map[il + 1];
            const int32_t * pr = (const int32_t *) rb_la->data;
            const int64_t k = lh.la_pred->ne[0], nt = ggml_nelements(lh.la_pred)/k;
            int32_t best_e = -1;
            int64_t best_c = 0, best_r = 1 << 30;
            for (int64_t t = 0; t < nt; ++t) {
                for (int64_t r = 0; r < k; ++r) {
                    const int32_t e = pr[t*k + r];
                    if (e < 0 || e >= g.lru.n_expert || sm[e] >= 0) continue;
                    int64_t c = 0, rb = r;
                    for (int64_t t2 = 0; t2 < nt; ++t2) {
                        for (int64_t r2 = 0; r2 < k; ++r2) {
                            if (pr[t2*k + r2] == e) { c++; rb = std::min(rb, r2); break; }
                        }
                    }
                    if (c > best_c || (c == best_c && rb < best_r)) { best_e = e; best_c = c; best_r = rb; }
                }
            }
            if (best_e >= 0) {
                ggml_backend_event_record(ea_up_ev, backend);
                ggml_backend_event_wait(ea_backend, ea_up_ev);   // now, on this thread (see fq_up_ev)
                ea_tl = il + 1; ea_e = best_e; ea_g = l.ig; ea_src = il;
                n_ea_req++;
                ea_st.store(1, std::memory_order_release);
            } else {
                n_ea_none++;
            }
        }
        if (hyb && cpu_after_up) {
            if (lh.up_wait) {
                if (up_ev == nullptr) {
                    up_ev = ggml_backend_event_new(ggml_backend_get_device(backend));
                }
                if (up_ev) {
                    ggml_backend_event_record(up_ev, backend);
                }
            }
            up_state.store(lh.up_wait && up_ev ? 1 : 2, std::memory_order_release);
        }

        if (hyb) {
            t_sync_us   += ts1 - ts0;
            const int64_t tu4 = ggml_time_us();
            t_upload_us    += tu4 - ts1 - (tu3 - tu2);
            t_up_plan_us   += tu0 - ts1;
            t_up_ensure_us += tu1 - tu0;
            t_up_wait_us   += tu2 - tu1;
            t_up_copy_us   += tu4 - tu3;
            up_bytes       += bytes;
            n_hybrid_calls++;
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + fills_late.size() + (hyb ? lh.cpu_experts.size() : 0) + ea_used_now;
        st.bytes  += bytes;

        if (!hyb) {
            // the next copy synchronizes the backend before it changes the slot map again
            ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
            const int32_t tl = il + 1;
            if (la_off && ids.size() <= (size_t) 8*n_expert_used && tl < (int32_t) layers.size() && la_gi[tl] != nullptr && layers[tl].ig == l.ig) {
                la_ids.assign((const int32_t *) rb_la->data, (const int32_t *) rb_la->data + ggml_nelements(lh.la_pred));
                la_src = il;
                n_la_all_jobs++;
                la_busy.store(true, std::memory_order_relaxed);
                la_job.store(tl, std::memory_order_release);
            }
            return true;
        }

        if (hm && (late_on || ids.size() != (size_t) n_expert_used || il >= (int32_t) excl.size() || excl[il].empty())) {
            GGML_ABORT("layer %d: host masks without a single-token hybrid lookup", il);
        }
        if (!late_on) {
            if (hm && il >= n_model_layers) {
                // host masks, a hot layer: the map is per pair (the graph looks it up by the pair index): a hot pair's slot,
                // the skip slot for a cold pair (id n_hot) and the experts the CPU computes
                const int32_t zs = g.n_slots;
                const std::vector<uint8_t> & x = excl[il];
                int32_t * mp = (int32_t *) lh.map_pin->data;
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int32_t e = ids[i];
                    const bool own = e >= 0 && e < (int32_t) x.size() && !x[e] && e < (int32_t) lh.map_dev.size();
                    mp[i] = own && lh.map_dev[e] != zs ? lh.map_dev[e] : llama_moe_cache::skip_slot;
                }
                n_hmask++;
            } else if (hm) {
                // host masks, a cold layer: the hot experts and the CPU's read the skip slot
                const int32_t zs = g.n_slots;
                const std::vector<uint8_t> & x = excl[il];
                int32_t * mp = (int32_t *) lh.map_pin->data;
                for (size_t e = 0; e < lh.map_dev.size(); ++e) {
                    mp[e] = (e < x.size() && x[e]) || lh.map_dev[e] == zs ? llama_moe_cache::skip_slot : lh.map_dev[e];
                }
                n_hmask++;
            } else if (ids.size() % n_expert_used == 0 && ids.size() <= (size_t) skip_batch()*n_expert_used && skip_ok(backend)) {
                // decode (up to MMVQ's batch limit): the experts the CPU computes (and skipped ones) give 0 on the device
                // without a read (multi-token ubatches read a whole zero slot per such pair before 2026-11-24)
                const int32_t zs = g.n_slots;
                std::transform(lh.map_dev.begin(), lh.map_dev.end(), (int32_t *) lh.map_pin->data,
                    [zs](int32_t s) { return s == zs ? llama_moe_cache::skip_slot : s; });
            } else {
                std::copy(lh.map_dev.begin(), lh.map_dev.end(), (int32_t *) lh.map_pin->data);
            }
            ggml_backend_tensor_set_async(backend, dst, lh.map_pin->data, 0, ggml_nbytes(dst));
        }
        if (fq_on && hyb && !shadow && g.lru.fr_on && ids.size() <= (size_t) 8*n_expert_used && fq_st.load(std::memory_order_acquire) == 0) {
            moe_cache_lru & L = g.lru;
            const int32_t ne = L.n_expert;
            // first use of queued experts (statistics)
            {
                const int32_t * sm = L.slot_map[il];
                for (int32_t e : ids) {
                    if (e >= 0 && e < ne && sm[e] >= L.t_n && fq_mark[l.ig][sm[e]]) {
                        (fq_mark[l.ig][sm[e]] == 1 ? n_fq_pred_used : n_fq_idle_used)++;
                        fq_mark[l.ig][sm[e]] = 0;
                    }
                }
            }
            fq_list.clear();
            auto residents = [&](int32_t tl, std::vector<int32_t> & out) {
                out.clear();
                const int32_t * sm = L.slot_map[tl];
                for (int32_t e = 0; e < ne; ++e) if (sm[e] >= L.t_n) out.push_back(e);
            };
            // takes a slot for (tl, e) with usage u under the rule; excl: residents that must not be the victim
            auto take = [&](int32_t tl, int32_t e, float u, std::vector<int32_t> & res, const std::function<bool(int32_t)> & excl, uint8_t mark) {
                const float * use = L.fr_use.data() + (size_t) tl*ne;
                if (u < L.fr_min) return false;
                int32_t s = -1;
                if ((int32_t) res.size() < L.fr_capl[tl] && L.head >= 0 && L.key_of[L.head] < 0) {
                    s = L.head;
                } else {
                    int32_t v = -1;
                    for (int32_t r : res) {
                        if (excl(r)) continue;
                        if (v < 0 || use[r] < use[v]) v = r;
                    }
                    if (v < 0 || u < use[v] + L.fr_mg) return false;
                    s = L.slot_map[tl][v];
                    res.erase(std::find(res.begin(), res.end(), v));
                }
                const int32_t vk = L.key_of[s];
                if (vk >= 0) L.slot_map[vk / ne][vk % ne] = -1;
                L.key_of[s] = tl*ne + e;
                L.slot_map[tl][e] = s;
                L.touch(s);
                res.push_back(e);
                fq_mark[l.ig][s] = mark;
                fq_list.push_back({ l.ig, tl, e, s });
                return true;
            };
            std::vector<int32_t> res;
            // the next layer's predicted experts, most predicted first
            const int32_t tl = il + 1;
            if (fq_pred > 0 && lh.la_pred != nullptr && tl < (int32_t) layers.size() && layers[tl].ig == l.ig && la_gi[tl] != nullptr && L.fr_capl.size() > (size_t) tl) {
                const int32_t * pr = (const int32_t *) rb_la->data;
                const int64_t k = lh.la_pred->ne[0], nt = ggml_nelements(lh.la_pred)/k;
                std::vector<int32_t> cand, cnt(ne, 0), best(ne, 1 << 20);
                for (int64_t t = 0; t < nt; ++t) {
                    for (int64_t r = 0; r < k; ++r) {
                        const int32_t e = pr[t*k + r];
                        if (e < 0 || e >= ne) continue;
                        if (cnt[e]++ == 0) cand.push_back(e);
                        best[e] = std::min<int32_t>(best[e], (int32_t) r);
                    }
                }
                std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : best[a] < best[b]; });
                residents(tl, res);
                const float * use = L.fr_use.data() + (size_t) tl*ne;
                int got = 0;
                for (int32_t e : cand) {
                    if (got >= fq_pred) break;
                    if (L.slot_map[tl][e] >= 0) continue;
                    const float bonus = fq_pprob ? fq_pbonus * (float) cnt[e] / (float) nt : fq_pbonus;
                    if (take(tl, e, use[e] + bonus, res, [&](int32_t r) { return cnt[r] > 0; }, 1)) { got++; n_fq_pred++; } else n_fq_skip++;
                }
            }
            // this layer's CPU-computed experts that earn a slot (delayed admission)
            if (fq_idle > 0 && !lh.cpu_experts.empty() && L.fr_capl.size() > (size_t) il) {
                std::vector<int32_t> c(lh.cpu_experts.begin(), lh.cpu_experts.end());
                const float * use = L.fr_use.data() + (size_t) il*ne;
                std::stable_sort(c.begin(), c.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
                std::vector<uint8_t> routed(ne, 0);
                for (int32_t e : ids) if (e >= 0 && e < ne) routed[e] = 1;
                residents(il, res);
                int got = 0;
                for (int32_t e : c) {
                    if (got >= fq_idle) break;
                    if (!take(il, e, use[e], res, [&](int32_t r) { return routed[r] != 0; }, 2)) break;   // monotone in usage
                    got++; n_fq_idle++;
                }
            }
            if (!fq_list.empty()) {
                // the side stream waits for this layer's uploads now, on this thread: ROCm refuses a wait (or a host sync) on an
                // event whose stream has since begun a graph capture, as when the worker issued it later (cfl1 2026-12-13)
                ggml_backend_event_record(fq_up_ev, backend);
                ggml_backend_event_wait(fq_backend, fq_up_ev);
                fq_src = il;
                fq_st.store(1, std::memory_order_release);
            }
        }
        n_cpu_experts += lh.cpu_experts.size();
        lh.planned = true;
        t_planned  = ggml_time_us();

        // lookahead: predict the next layer from this layer's expert input
        const int32_t tl = il + 1;
        if (la_backend && lh.la_pred != nullptr && tl < (int32_t) layers.size() && la_gi[tl] != nullptr && layers[tl].ig == l.ig) {
            la_ids.assign((const int32_t *) rb_la->data, (const int32_t *) rb_la->data + ggml_nelements(lh.la_pred));
            la_src = il;
            la_busy.store(true, std::memory_order_relaxed);
            la_job.store(tl, std::memory_order_release);
        }

        return true;
    }

    // the saved offsets: one line per setup, "<key>\t<offset>"
    void tune_setup(const llama_model & model) {
        const char * f = getenv("LLAMA_MOE_TUNE_FILE");
        if (f != nullptr) {
            tune_file = strcmp(f, "0") == 0 ? "" : f;
        } else if (const char * x = getenv("XDG_CACHE_HOME"); x && *x) {
            tune_file = std::string(x) + "/tandem/share-tune.tsv";
        } else if (const char * h = getenv("HOME"); h && *h) {
            tune_file = std::string(h) + "/.cache/tandem/share-tune.tsv";
        }
#if defined(_WIN32)
        // Windows usually sets neither (issue #7): %LOCALAPPDATA%\tandem, as llama.cpp's cache directory
        else if (const char * la = getenv("LOCALAPPDATA"); la && *la) {
            tune_file = std::string(la) + "\\tandem\\share-tune.tsv";
        }
#endif
        std::string k = model.desc() + " " + std::to_string(model.size() >> 20) + " MiB";
        for (const device & d : devices) {
            if (d.host_bytes > 0) {
                k += " | " + std::string(ggml_backend_dev_description(ggml_backend_get_device(d.backend))) + " " + std::to_string(d.buf_size >> 20) + " MiB";
            }
        }
        k += " | RAM " + std::to_string(llama_moe_ram_limit() >> 30) + " GiB | " + std::to_string(n_threads) + " threads | k " + std::to_string(rule_k).substr(0, 4);
        for (char & c : k) { if (c == '\t' || c == '\n') c = ' '; }
        tune_key = k;
        if (tune_file.empty()) {
            return;
        }
        std::ifstream in(tune_file);
        for (std::string line; std::getline(in, line); ) {
            const size_t t = line.rfind('\t');
            if (t != std::string::npos && line.compare(0, t, tune_key) == 0 && t == tune_key.size()) {
                share_off = std::clamp(atof(line.c_str() + t + 1), -0.4, 0.4);
                tune_hold = 4096;
                tune_from_file = true;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: hybrid share tuner: %s (%s)\n", tune_from_file ? ("offset " + std::to_string(share_off).substr(0, 5) + " from " + tune_file).c_str()
            : ("no saved offset in " + tune_file).c_str(), tune_key.c_str());
    }
    void tune_save() const {
        if (tune_file.empty() || tune_key.empty()) {
            return;
        }
        std::vector<std::string> lines;
        {
            std::ifstream in(tune_file);
            for (std::string line; std::getline(in, line); ) {
                const size_t t = line.rfind('\t');
                if (!(t == tune_key.size() && line.compare(0, t, tune_key) == 0)) {
                    lines.push_back(line);
                }
            }
        }
        char v[32];
        snprintf(v, sizeof(v), "%.1f", share_off);
        lines.push_back(tune_key + "\t" + v);
        std::error_code ec;
        const std::filesystem::path fp(tune_file);
        if (fp.has_parent_path()) {
            std::filesystem::create_directories(fp.parent_path(), ec);
        }
        const std::string tmp = tune_file + ".tmp" + std::to_string(ggml_time_us());
        FILE * fo = fopen(tmp.c_str(), "w");
        if (fo == nullptr) {
            return;
        }
        for (const auto & l : lines) { fprintf(fo, "%s\n", l.c_str()); }
        fclose(fo);
        std::filesystem::rename(tmp, fp, ec);
    }

    // share tuner, after each timed ubatch: ok = this ubatch ran with the CPU path in the held state (no gate probe)
    void tune_step(int64_t n_tok, bool ok, double span_us) {
        if (!ok) {
            if (tune_active) { // a gate probe or the path off: drop the trial, retry after the hold
                tune_active = false;
                tune_delta  = 0.0;
                tune_count  = 0;
            }
            return;
        }
        if (!tune_active) {
            if (++tune_count < tune_hold) {
                return;
            }
            tune_active = true;
            tune_count = tune_cycles = 0;
            tune_arm = 0;
            for (auto & a : acc_arm) { a = span_acc(); }
            tune_samples.clear();
            tune_delta = -0.1;
            n_tune_trials++;
            return; // the next ubatch is the first of arm 0
        }
        acc_arm[tune_arm].us[n_tok] += span_us;
        acc_arm[tune_arm].n[n_tok]++;
        tune_samples.push_back({(uint8_t) tune_arm, (uint8_t) tune_cycles, (uint8_t) n_tok, (float) span_us});
        if (++tune_count < tune_block) {
            return;
        }
        tune_count = 0;
        tune_arm = (tune_arm + 1) % 3;
        if (tune_arm == 0 && ++tune_cycles >= tune_ncycle) {
            // mean span per ubatch size, weighted by the smallest count over the arms
            double t[3] = {0.0, 0.0, 0.0};
            for (int b = 1; b <= 8; ++b) {
                const int w = std::min({acc_arm[0].n[b], acc_arm[1].n[b], acc_arm[2].n[b]});
                if (w >= 8) {
                    for (int a = 0; a < 3; ++a) { t[a] += w*acc_arm[a].us[b]/acc_arm[a].n[b]; }
                }
            }
            // paired test: each ubatch's span over its size's mean in this trial, averaged per (arm, cycle) block; the log
            // ratio of an arm's block to the base arm's block in the same cycle, its mean and standard error over the cycles
            double m[9] = {}; int mn[9] = {};
            for (const auto & x : tune_samples) { m[x.n] += x.us; mn[x.n]++; }
            for (int b = 0; b <= 8; ++b) { m[b] = mn[b] ? m[b]/mn[b] : 0.0; }
            double blk[3][tune_ncycle] = {}; int bn[3][tune_ncycle] = {};
            for (const auto & x : tune_samples) {
                if (m[x.n] > 0.0 && x.cycle < tune_ncycle) { blk[x.arm][x.cycle] += x.us/m[x.n]; bn[x.arm][x.cycle]++; }
            }
            // this trial's cycles join the evidence since the last move (the newest 64 per arm); an arm wins after two trials when
            // the pooled mean beats the margin and 2 standard errors (3 to go back the way it came) and this trial agrees
            double lr_mean[3] = {}, lr_se[3] = {};
            for (int a : {0, 2}) {
                for (int c = 0; c < tune_ncycle; ++c) {
                    if (bn[a][c] && bn[1][c]) { tune_ev[a].push_back((float) std::log((blk[a][c]/bn[a][c])/(blk[1][c]/bn[1][c]))); }
                }
                if (tune_ev[a].size() > 64) { tune_ev[a].erase(tune_ev[a].begin(), tune_ev[a].end() - 64); }
                double sum = 0.0, sq = 0.0; const int k = (int) tune_ev[a].size();
                for (float v : tune_ev[a]) { sum += v; sq += (double) v*v; }
                lr_mean[a] = k ? sum/k : 0.0;
                lr_se[a]   = k > 1 ? std::sqrt(std::max(0.0, (sq - sum*sum/k)/(k - 1))/k) : 1.0;
            }
            int best = 1;
            if (t[1] > 0.0 && tune_reversals < 2) {
                for (int a : {0, 2}) {
                    const int  dir_a = a == 0 ? -1 : 1;
                    const double z   = dir_a == -tune_last_dir ? 3.0 : 2.0;
                    // both sides faster than the base is no slope but drift or noise (Maya-S 128 GB: -4.5%/-4.3%, moved
                    // and the next start moved back): no win then
                    const bool win = (int) tune_ev[a].size() >= 2*tune_ncycle && t[a] < t[1] &&
                                     lr_mean[a] < -std::max(tune_margin, z*lr_se[a]) && lr_mean[2 - a] > -tune_margin;
                    if (win && (best == 1 || lr_mean[a] < lr_mean[best])) { best = a; }
                }
            }
            const double old = share_off;
            tune_active = false;
            tune_delta  = 0.0;
            const int dir = best == 0 ? -1 : best == 2 ? 1 : 0;
            const bool reverse = dir != 0 && dir == -tune_last_dir;
            // a side looks faster by more than one standard error but is not clear yet: look again soon (with only the margin,
            // Maya-S 128 GB leaned all run at -1 to -3% and paid for 13 trials)
            bool leaning = false;
            for (int a : {0, 2}) {
                leaning |= best == 1 && tune_reversals < 2 && lr_mean[a] < -std::max(tune_margin, lr_se[a]) && lr_mean[2 - a] > -tune_margin;
            }
            if (dir != 0) {
                share_off = std::clamp(share_off + 0.1*dir, -0.4, 0.4);
                if (reverse) { tune_reversals++; }
                tune_last_dir = dir;
                for (auto & e : tune_ev) { e.clear(); }
            }
            if (share_off != old) {
                n_tune_moves++;
                tune_hold = tune_reversals >= 2 ? (1 << 30) : 128; // two reversals: stop trying for this run
                tune_save();
                LLAMA_LOG_INFO("llama_moe_cache: hybrid share tuner: offset %+.1f -> %+.1f (span %.0f / %.0f / %.0f us at %+.1f / 0 / +0.1, pooled %+.2f%%/%+.2f%% se %.2f/%.2f, share now %.2f)\n",
                    old, share_off, t[0], t[1], t[2], -0.1, 100*lr_mean[0], 100*lr_mean[2], 100*lr_se[0], 100*lr_se[2], cur_share());
            } else if (leaning) {
                tune_hold = 128; // look again soon
                LLAMA_LOG_INFO("llama_moe_cache: hybrid share tuner: offset %+.1f leans (span %.0f / %.0f / %.0f us, pooled %+.2f%%/%+.2f%% se %.2f/%.2f)\n", share_off, t[0], t[1], t[2], 100*lr_mean[0], 100*lr_mean[2], 100*lr_se[0], 100*lr_se[2]);
            } else {
                tune_hold = tune_reversals >= 2 ? (1 << 30) : std::min(2*tune_hold, 4096);
                if (!tune_from_file && n_tune_trials >= 3) { // held three trials: save it, so the next start skips the search
                    tune_save();
                    tune_from_file = true;
                }
                LLAMA_LOG_INFO("llama_moe_cache: hybrid share tuner: offset %+.1f holds (span %.0f / %.0f / %.0f us, pooled %+.2f%%/%+.2f%% se %.2f/%.2f)\n", share_off, t[0], t[1], t[2], 100*lr_mean[0], 100*lr_mean[2], 100*lr_se[0], 100*lr_se[2]);
            }
            return;
        }
        tune_delta = tune_arm == 0 ? -0.1 : tune_arm == 1 ? 0.0 : 0.1;
    }

    // auto mode A/B gate, at the slot map copy of each cached layer (after the sync): times each ubatch from the first to the
    // last cached layer, and switches the CPU path for the next graphs
    void gate_step(int32_t il, int64_t n_tok, bool hyb, int64_t t) {
        // with shadow passes the CPU path stays on: they compute the RAM-resident misses on it (set_shadow)
        if (n_tok < 1 || n_tok > 8 || n_shadow_calls > 0) {
            return;
        }
        if (il == il_first) {
            // a pair of windows spans a break in decode (a prompt, a new request, idle): the two saw different conversations
            // (2026-12-19, shared MTP 36k: an "off" window at the short warm-up requests beat an "on" window at 32k depth, the gate
            // stayed off for half the run, 70 vs 104 tok/s pinned on). Drop this pair, go back to the decision and try again some
            // ubatches later (LLAMA_MOE_GATE_GAP_MS, default 50; =0 off). Until 2026-12-28 two windows of 48 had to fit in one answer
            // and the probe restarted in the other state: with answers of ~50 rounds it never ended (3060 Ti: 56 -> 7 tok/s)
            static const int64_t gap_us = 1000*(getenv("LLAMA_MOE_GATE_GAP_MS") ? atoll(getenv("LLAMA_MOE_GATE_GAP_MS")) : 50);
            if (gap_us > 0 && gate_phase != 0 && t_last_end > 0 && t - t_last_end > gap_us) {
                acc_on = acc_off = span_acc();
                gate_wait    = ++gate_cut >= 16 ? 256 : 4;
                gate_cut     = gate_cut >= 16 ? 0 : gate_cut;
                gate_phase   = 0;
                gate_count   = 0;
                gate_changed = gate_changed || (path_on != gate_on && !store_gate_path());
                path_on      = gate_on;
                n_gate_void++;
            }
            t_first   = t;
            n_tok_cur = n_tok;
            // exclusive store mode has the CPU path in the graphs in both states (store_gate_path): there the state is the share in use. Until
            // 2026-12-28 every ubatch counted as "on", the comparison read 0 vs 0 us and the gate never decided
            ubatch_on = store_gate_path() ? path_on.load() : hyb;
        }
        if (il == il_last) {
            t_last_end = t;
        }
        if (il != il_last || t_first == 0 || n_tok != n_tok_cur) {
            return;
        }
        span_acc & acc = ubatch_on ? acc_on : acc_off;
        t_first_last = t_first;
        acc.us[n_tok] += (double) (t - t_first);
        acc.n[n_tok]++;
        (ubatch_on ? n_ubatch_on : n_ubatch_off)++;
        const double t_span = (double) (t - t_first);
        t_first = 0;
        if (gate_phase == 0 && ubatch_on == gate_on) {
            gate_ref[n_tok] = gate_ref[n_tok] > 0.0 ? 0.9*gate_ref[n_tok] + 0.1*t_span : t_span;
        }
        if (share_tune && share_rule && hybrid_auto) {
            tune_step(n_tok, ubatch_on && gate_phase == 0 && gate_on, (double) (t - t_first_last));
        }

        auto set_path = [&](bool on) {
            gate_changed = gate_changed || (path_on != on && !store_gate_path()); // store mode: the same graphs in both states
            path_on = on;
        };
        ++gate_count;
        if (gate_phase == 1 && gate_count >= 8) {
            // the probed state is clearly slower than the decision was just before: end the probe, do not finish its window
            const span_acc & pa = gate_on ? acc_off : acc_on;
            double t_probe = 0.0, t_ref = 0.0;
            int n_ref = 0;
            for (int b = 1; b <= 8; ++b) {
                if (pa.n[b] > 0 && gate_ref[b] > 0.0) {
                    t_probe += pa.us[b];
                    t_ref   += pa.n[b]*gate_ref[b];
                    n_ref   += (int) pa.n[b];
                }
            }
            if (n_ref >= 8 && t_probe > 1.5*t_ref) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid gate: probe of '%s' ended after %d ubatches (%.0f us vs %.0f us)\n",
                    gate_on ? "off" : "on", gate_count, t_probe/n_ref, t_ref/n_ref);
                gate_hold  = std::min(8*std::max(2*gate_hold, 256), 32768);
                gate_wait  = 0;
                gate_pairs = gate_cut = 0;
                sum_on = sum_off = span_acc();
                gate_phase = 0;
                gate_count = 0;
                n_gate_short++;
                set_path(gate_on);
                return;
            }
        }
        if (gate_count < (gate_phase == 0 ? (gate_wait > 0 ? gate_wait : gate_hold) : gate_win)) {
            return;
        }
        gate_count = 0;
        if (gate_phase == 0) {
            // probe the other state, then measure the decision right after it, so both see about the same conversation
            acc_on = acc_off = span_acc();
            gate_phase = 1;
            set_path(!gate_on);
            n_gate_probes += gate_wait == 0;
        } else if (gate_phase == 1) {
            gate_phase = 2;
            set_path(gate_on);
        } else {
            for (int b = 1; b <= 8; ++b) {
                sum_on.us[b]  += acc_on.us[b];
                sum_on.n[b]   += acc_on.n[b];
                sum_off.us[b] += acc_off.us[b];
                sum_off.n[b]  += acc_off.n[b];
            }
            gate_cut = 0;
            if (++gate_pairs < gate_probe/gate_win) {
                acc_on = acc_off = span_acc();
                gate_wait  = 1;
                gate_phase = 1;
                set_path(!gate_on);
                return;
            }
            acc_on  = sum_on;
            acc_off = sum_off;
            sum_on  = sum_off = span_acc();
            gate_pairs = 0;
            gate_wait  = 0;
            // compare the mean span of each ubatch size seen in both windows, weighted by the smaller count
            double t_on = 0.0, t_off = 0.0;
            for (int b = 1; b <= 8; ++b) {
                const int w = std::min(acc_on.n[b], acc_off.n[b]);
                if (w >= 4) {
                    t_on  += w*acc_on.us[b]/acc_on.n[b];
                    t_off += w*acc_off.us[b]/acc_off.n[b];
                }
            }
            // the CPU path stays on only if it wins by 2%: in a tie it costs CPU time and cache admissions for nothing
            // (at 24 GiB of Qwen3.8 Q2_0 the two are within 2% and keeping the old decision on a tie lost 2-7%)
            bool on = gate_on;
            if (t_on > 0.0 && t_off > 0.0) {
                on = t_on < 0.98*t_off;
            }
            gate_hold = on == gate_on ? std::min(std::max(2*gate_hold, 256), 4096) : 256;
            // a probe of the losing state costs its whole window (at 4 GiB, 48 ubatches that upload every miss): when one state
            // wins by 15% or more, wait 8x longer before the next probe (LLAMA_MOE_GATE_BACKOFF=0: the old schedule)
            static const bool backoff = !getenv("LLAMA_MOE_GATE_BACKOFF") || atoi(getenv("LLAMA_MOE_GATE_BACKOFF")) != 0;
            if (backoff && on == gate_on && t_on > 0.0 && t_off > 0.0 && std::min(t_on, t_off) < 0.85*std::max(t_on, t_off)) {
                gate_hold = std::min(8*gate_hold, 32768);
            }
            LLAMA_LOG_INFO("llama_moe_cache: hybrid gate: span on %.0f us, off %.0f us, hold %d\n", t_on, t_off, gate_hold);
            if (on != gate_on) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid gate: CPU path %s (ubatch span with it %.0f us, without %.0f us)\n",
                    on ? "on" : "off", t_on, t_off);
            }
            n_gate_off += on ? 0 : 1;
            gate_on    = on;
            gate_phase = 0;
            set_path(gate_on);
        }
    }

    // hybrid mode: the copy of cpu_out (or a view of it) to the device, after the GPU has been given the cached experts:
    // the CPU computes the missed experts of the layer meanwhile, then uploads the weighted sum
    bool copy_out(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
        const ggml_tensor * base = src->view_src ? src->view_src : src;
        const auto it = layer_of_out.find(base);
        if (it == layer_of_out.end()) {
            return false;
        }
        layer & l = layers[it->second];
        GGML_ASSERT(l.planned && "MoE cache hybrid mode: cpu_out copied without a hybrid slot map copy");
        l.planned = false;
        // the scheduler does not wait for the expert uploads before this callback, the controller below expects it did
        ggml_backend_synchronize(backend);
        wb_sync(gpu_only_arena(true) ? backend : nullptr);
        const int64_t tw0 = ggml_time_us();
        wait_cpu();
        const int64_t tw1 = ggml_time_us();
        t_gap_us  += tw0 - t_planned;
        t_wait_us += tw1 - tw0;
        if (hybrid_auto) {
            // waited: the CPU was late; idle: the CPU finished before the GPU side reached cpu_out
            share_update(tw1 - tw0, std::max<int64_t>(0, (tw0 - l.t_start) - l.t_job));
        }
        GGML_ASSERT((int64_t) l.out.size() == ggml_nelements(src));
        std::copy(l.out.begin(), l.out.end(), (float *) src->data);
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(dst));
        return true;
    }

    cpu_graph & get_cpu_graph(const layer & l, int64_t n_pairs) {
        cpu_graph & cg = cpu_graphs[n_pairs];
        if (cg.gf && cg.act == l.act && cg.limit == l.limit) {
            return cg;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        cg = cpu_graph();
        cg.ctx.reset(ggml_init(params));
        ggml_context * c = cg.ctx.get();

        cg.x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, n_embd, 1, n_pairs);
        cg.sel = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, n_pairs);
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        if (l.gate_up) {
            ggml_tensor * gu = cg.mm_gate_up = ggml_mul_mat_id(c, l.gate_up, cg.x, cg.sel);
            const int64_t n_ff = gu->ne[0]/2;
            gate = ggml_view_3d(c, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
            up   = ggml_view_3d(c, gu, n_ff, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], n_ff*gu->nb[0]);
        } else {
            up   = cg.mm_up   = ggml_mul_mat_id(c, l.up,   cg.x, cg.sel);
            gate = cg.mm_gate = ggml_mul_mat_id(c, l.gate, cg.x, cg.sel);
        }
        ggml_tensor * act = l.act == llama_moe_cache::ACT_SWIGLU_CLAMP ?
            ggml_swiglu_clamp(c, gate, up, l.limit) : ggml_swiglu_split(c, gate, up);
        cg.y = cg.mm_down = ggml_mul_mat_id(c, l.down, act, cg.sel); // [n_embd, 1, n_pairs]

        cg.gf = ggml_new_graph_custom(c, 16, false);
        ggml_build_forward_expand(cg.gf, cg.y);

        cg.buf.reset(ggml_backend_alloc_ctx_tensors(c, cpu_backend.get()));
        GGML_ASSERT(cg.buf);
        cg.act   = l.act;
        cg.limit = l.limit;
        return cg;
    }

    // the kernel: y[t] += w * down_e(act(gate_e x[t], up_e x[t])) for the CPU's pairs, with ggml's CPU dot products
    void compute_cpu_kernel(layer & l, int64_t n_tokens, int64_t n_used) {
        const float * xp = l.pf_job ? (const float *) pf_x->data : l.x.data();
        float * outp = l.pf_job ? (float *) pf_out->data : l.out.data();
        const int32_t zero = groups[l.ig].n_slots;
        const int32_t l_il = (int32_t) (&l - layers.data());
        // pairs grouped by expert, in the order of the experts' first use
        kexperts.clear();
        kpair_tok.clear();
        kpair_wi.clear();
        if (l.pf_job) {
            // many tokens and experts: one pass that counts, one that fills (the same order as below)
            kfirst.assign(l.map_dev.size(), -1);
            kcount.assign(l.cpu_experts.size(), 0);
            for (size_t i = 0; i < l.cpu_experts.size(); ++i) {
                kfirst[l.cpu_experts[i]] = (int32_t) i;
            }
            for (int64_t i = 0; i < n_tokens*n_used; ++i) {
                if (kfirst[l.ids[i]] >= 0) {
                    kcount[kfirst[l.ids[i]]]++;
                }
            }
            int32_t p = 0;
            for (size_t i = 0; i < l.cpu_experts.size(); ++i) {
                if (kcount[i] > 0) {
                    kexperts.push_back({ l.cpu_experts[i], p, p + kcount[i] });
                }
                const int32_t n = kcount[i];
                kcount[i] = p;
                p += n;
            }
            kpair_tok.resize(p);
            kpair_wi.resize(p);
            for (int64_t i = 0; i < n_tokens*n_used; ++i) {
                const int32_t x = kfirst[l.ids[i]];
                if (x >= 0) {
                    kpair_tok[kcount[x]] = (int32_t) (i/n_used);
                    kpair_wi[kcount[x]++] = (int32_t) i;
                }
            }
        } else
        for (int32_t e : l.cpu_experts) {
            kexpert ke = { e, (int32_t) kpair_tok.size(), 0 };
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t k = 0; k < n_used; ++k) {
                    if (l.ids[t*n_used + k] == e && l.map_dev[e] == zero) {
                        kpair_tok.push_back((int32_t) t);
                        kpair_wi.push_back((int32_t) (t*n_used + k));
                    }
                }
            }
            ke.p1 = (int32_t) kpair_tok.size();
            if (ke.p1 > ke.p0) {
                kexperts.push_back(ke);
            }
        }
        const int64_t n_pairs = kpair_tok.size();
        if (n_pairs == 0) {
            return;
        }
        if (!l.pf_job) {
            prof_exp += kexperts.size();
            prof_pairs += n_pairs;
            prof_jobs++;
        }
        const int64_t tp0 = ggml_time_us();

        const ggml_tensor * wg = l.gate_up ? l.gate_up : l.gate;
        const ggml_tensor * wu = l.gate_up ? l.gate_up : l.up;
        const ggml_tensor * wd = l.down;
        const int64_t n_ff    = l.down->ne[0];
        const int64_t u_off   = l.gate_up ? n_ff : 0;   // row offset of up in a fused gate_up
        const auto * tr_gu = ggml_get_type_traits_cpu(wg->type);
        const auto * tr_d  = ggml_get_type_traits_cpu(wd->type);
        GGML_ASSERT(tr_gu->vec_dot && tr_d->vec_dot && (l.gate_up || wu->type == wg->type));
        const auto * tr_xq = ggml_get_type_traits_cpu(tr_gu->vec_dot_type);
        const auto * tr_aq = ggml_get_type_traits_cpu(tr_d->vec_dot_type);
        const size_t xq_row = ggml_row_size(tr_gu->vec_dot_type, n_embd);
        const size_t aq_row = ggml_row_size(tr_d->vec_dot_type, n_ff);
        const bool fast = q2_dot && wg->type == GGML_TYPE_Q2_0 && wu->type == GGML_TYPE_Q2_0 && wd->type == GGML_TYPE_Q2_0 &&
            tr_gu->vec_dot_type == GGML_TYPE_Q8_0 && tr_d->vec_dot_type == GGML_TYPE_Q8_0 && n_embd % 64 == 0 && n_ff % 64 == 0;
        const int64_t nbx = n_embd/64, nbf = n_ff/64;
        // i-quant experts with 2+ tokens: one decode of each row for all of an expert's tokens (llama-moe-iq.h, ggml's results)
        const llama_moe_iq::dot_mt_t mt_gu = fast ? nullptr : iq_mt(wg->type);
        const llama_moe_iq::dot_mt_t mt_d  = fast ? nullptr : iq_mt(wd->type);
        const int32_t mt_min_gu = iq_choose(wg->type).min_nt, mt_min_d = iq_choose(wd->type).min_nt;

        // the expert input of each token with CPU pairs, quantized once (and prepared for the fast path), one token per thread
        kxq.resize(xq_row*n_tokens);
        if (fast) {
            kxp.resize(nbx*n_tokens);
            kap.resize(nbf*n_pairs);
        }
        kact.resize(n_pairs*n_ff);
        kaq.resize(aq_row*n_pairs);
        ktok.clear();
        kseen.assign(n_tokens, 0);
        for (const int32_t t : kpair_tok) {
            kseen[t] = 1;
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (kseen[t]) {
                ktok.push_back((int32_t) t);
            }
        }
        const int64_t n_qtok = ktok.size();
        auto prep_tok = [&](int64_t t) {
            tr_xq->from_float(xp + t*n_embd, kxq.data() + t*xq_row, n_embd);
            if (fast) {
                q2_prepare((const q8_block *) (kxq.data() + t*xq_row), n_embd, kxp.data() + t*nbx);
            }
        };
        if (n_qtok == 1) {
            prep_tok(ktok[0]);
        } else {
            pool_run([&](int) {
                for (int64_t i; (i = pool_next.fetch_add(1, std::memory_order_relaxed)) < n_qtok; ) {
                    prep_tok(ktok[i]);
                }
            });
        }
        const bool dot4 = fast && q2_dot4 != nullptr;
        if (dot4 && dot4_check) {
            // once: the 4-row kernel against the 1-row one on real data (LLAMA_MOE_CPU_DOT4_CHECK=1)
            dot4_check = false;
            const kexpert & ke = kexperts[0];
            const char * bg = (const char *) expert_data(l, l_il, wg, ke.e);
            float o4[4];
            q2_dot4(n_embd, (const q2_block *) bg, wg->nb[1], kxp.data() + kpair_tok[ke.p0]*nbx, o4);
            for (int r = 0; r < 4; ++r) {
                const float o1 = q2_dot(n_embd, (const q2_block *) (bg + r*wg->nb[1]), kxp.data() + kpair_tok[ke.p0]*nbx);
                LLAMA_LOG_INFO("llama_moe_cache: dot4 check row %d: %.9g vs %.9g %s\n", r, o4[r], o1, o4[r] == o1 ? "same" : "DIFFERENT");
            }
        }
        const int64_t tp1 = ggml_time_us();

        // rows per gate/up work item (LLAMA_MOE_CPU_RB, a multiple of 4 up to 256; default 16): larger items read longer
        // contiguous runs of each expert's rows (hardware prefetch); the down phase keeps 16-row output blocks
        static const int64_t rb_a = [] {
            const char * v = getenv("LLAMA_MOE_CPU_RB");
            const int64_t r = v ? atoll(v) : 16;
            return std::clamp<int64_t>(r - r % 4, 4, 256);
        }();
        // LLAMA_MOE_CPU_DOWN_PE=<rows> (opt-in): down work items are (expert, block of <rows> output rows), each reading one
        // contiguous run of the expert's down rows; their outputs go to a per-pair buffer, summed afterwards in the same
        // order as the default (expert order, then pair order), so the result is the same bits
        static const int64_t rb_pe = [] {
            const char * v = getenv("LLAMA_MOE_CPU_DOWN_PE");
            const int64_t r = v ? atoll(v) : 0;
            return r <= 0 ? (int64_t) 0 : std::clamp<int64_t>(r - r % 4, 4, 4096);
        }();
        constexpr int64_t rb = 16;  // rows per down output block
        const int64_t nb_ff = (n_ff + rb_a - 1)/rb_a;
        const int64_t nb_e  = (n_embd + rb - 1)/rb;
        const bool clamp = l.act == llama_moe_cache::ACT_SWIGLU_CLAMP;
        const bool oai   = l.act == llama_moe_cache::ACT_SWIGLU_OAI;
        const float limit = l.limit;
        // expert biases: gate and up here; down only for a prefill job (its pairs' router weights are zeroed on the device),
        // in decode the device adds w*b_down for the CPU's pairs itself (they read the zero slot, then the bias is added)
        const float * bgb = l.b_gate_up ? (const float *) l.b_gate_up->data : l.b_gate ? (const float *) l.b_gate->data : nullptr;
        const float * bub = l.b_gate_up ? (const float *) l.b_gate_up->data + n_ff : l.b_up ? (const float *) l.b_up->data : nullptr;
        const int64_t bgu_e = l.b_gate_up ? 2*n_ff : n_ff;  // bias stride per expert
        const float * bdb = l.pf_job && l.b_down ? (const float *) l.b_down->data : nullptr;

        // LLAMA_MOE_CPU_HOT_TEST=1 (measurement): the phases run twice, the second time with the experts' weights hot in the
        // caches; the second run's output is the one kept, both times are summed (an upper bound for pre-reading the experts)
        static const bool hot_test = getenv("LLAMA_MOE_CPU_HOT_TEST") != nullptr;
        std::vector<float> out_save;
        if (hot_test && !l.pf_job) {
            out_save = l.out;
        }
        int64_t tp2 = 0, tp3 = 0, tp4 = 0;
        for (int rep = 0; rep < (hot_test && !l.pf_job ? 2 : 1); ++rep) {
        const int64_t tr0 = ggml_time_us();
        if (rep == 1) {
            l.out = out_save;
        }
        // A: gate and up rows, then the activation, per (expert, row block)
        const int64_t n_items_a = (int64_t) kexperts.size()*nb_ff;
        kord.resize(kexperts.size());
        for (size_t i = 0; i < kexperts.size(); ++i) {
            kord[i] = (int32_t) i;
        }
        if (ready_first && arena && arena_store && !l.pf_job && kexperts.size() > 1) {
            const auto it_late = std::stable_partition(kord.begin(), kord.end(), [&](int32_t i) { return arena->ready(l_il, kexperts[i].e); });
            if (it_late != kord.end()) {
                n_rf_jobs++;
                n_rf_late += kord.end() - it_late;
            }
        }
        prof_ph = l.pf_job ? 0 : 1;
        pool_run([&](int) {
            float g[256*8], u[256*8];
            for (int64_t it; (it = pool_next.fetch_add(1, std::memory_order_relaxed)) < n_items_a; ) {
                const kexpert & ke = kexperts[kord[it/nb_ff]];
                const int64_t r0 = (it % nb_ff)*rb_a, r1 = std::min(r0 + rb_a, n_ff);
                const char * bg = (const char *) expert_data(l, l_il, wg, ke.e);
                const char * bu = (const char *) expert_data(l, l_il, wu, ke.e);
                for (int32_t p = ke.p0; p < ke.p1; p += 8) {
                    const int32_t pn = std::min<int32_t>(8, ke.p1 - p);
                    if (dot4 && (r1 - r0) % 4 == 0) {
                        for (int32_t q = 0; q < pn; ++q) {
                            const q2_act * xp = kxp.data() + kpair_tok[p + q]*nbx;
                            for (int64_t r = r0; r < r1; r += 4) {
                                q2_dot4(n_embd, (const q2_block *) (bg + r*wg->nb[1]), wg->nb[1], xp, &g[q*rb_a + r - r0]);
                                q2_dot4(n_embd, (const q2_block *) (bu + (r + u_off)*wu->nb[1]), wu->nb[1], xp, &u[q*rb_a + r - r0]);
                            }
                        }
                    } else if (mt_gu && pn >= mt_min_gu) {
                        const void * ys[8];
                        float og[8], ou[8];
                        for (int32_t q = 0; q < pn; ++q) {
                            ys[q] = kxq.data() + kpair_tok[p + q]*xq_row;
                        }
                        for (int64_t r = r0; r < r1; ++r) {
                            mt_gu(n_embd, bg + r*wg->nb[1], ys, pn, og);
                            mt_gu(n_embd, bu + (r + u_off)*wu->nb[1], ys, pn, ou);
                            for (int32_t q = 0; q < pn; ++q) {
                                g[q*rb_a + r - r0] = og[q];
                                u[q*rb_a + r - r0] = ou[q];
                            }
                        }
                    } else
                    for (int64_t r = r0; r < r1; ++r) {
                        for (int32_t q = 0; q < pn; ++q) {
                            if (fast) {
                                const q2_act * xp = kxp.data() + kpair_tok[p + q]*nbx;
                                g[q*rb_a + r - r0] = q2_dot(n_embd, (const q2_block *) (bg + r*wg->nb[1]), xp);
                                u[q*rb_a + r - r0] = q2_dot(n_embd, (const q2_block *) (bu + (r + u_off)*wu->nb[1]), xp);
                                continue;
                            }
                            const void * xq = kxq.data() + kpair_tok[p + q]*xq_row;
                            tr_gu->vec_dot((int) n_embd, &g[q*rb_a + r - r0], 0, bg + r*wg->nb[1], 0, xq, 0, 1);
                            tr_gu->vec_dot((int) n_embd, &u[q*rb_a + r - r0], 0, bu + (r + u_off)*wu->nb[1], 0, xq, 0, 1);
                        }
                    }
                    for (int32_t q = 0; q < pn; ++q) {
                        float * a = kact.data() + (p + q)*n_ff;
                        for (int64_t r = r0; r < r1; ++r) {
                            float gv = g[q*rb_a + r - r0], uv = u[q*rb_a + r - r0];
                            if (bgb) {
                                gv += bgb[ke.e*bgu_e + r];
                            }
                            if (bub) {
                                uv += bub[ke.e*bgu_e + r];
                            }
                            if (oai) {
                                gv = std::min(gv, limit);
                                uv = std::clamp(uv, -limit, limit);
                                a[r] = gv/(1.0f + expf(1.702f*(-gv)))*(uv + 1.0f);
                                continue;
                            }
                            if (clamp) {
                                gv = std::min(gv, limit);
                                uv = std::clamp(uv, -limit, limit);
                            }
                            a[r] = gv/(1.0f + expf(-gv))*uv;
                        }
                    }
                }
            }
        });
        prof_ph = 0;
        tp2 = ggml_time_us();
        // A2: the activations quantized for the down projection
        pool_run([&](int) {
            for (int64_t p; (p = pool_next.fetch_add(1, std::memory_order_relaxed)) < n_pairs; ) {
                tr_aq->from_float(kact.data() + p*n_ff, kaq.data() + p*aq_row, n_ff);
                if (fast) {
                    q2_prepare((const q8_block *) (kaq.data() + p*aq_row), n_ff, kap.data() + p*nbf);
                }
            }
        });
        tp3 = ggml_time_us();
        if (rb_pe > 0) {
            // B (per expert): y[p, r] for each pair of the item's expert, then the weighted sums per output row block
            kdy.resize(n_pairs*n_embd);
            const int64_t nb_pe = (n_embd + rb_pe - 1)/rb_pe;
            const int64_t n_items_b = (int64_t) kexperts.size()*nb_pe;
            prof_ph = l.pf_job ? 0 : 2;
            pool_run([&](int) {
                for (int64_t it; (it = pool_next.fetch_add(1, std::memory_order_relaxed)) < n_items_b; ) {
                    const kexpert & ke = kexperts[it/nb_pe];
                    const int64_t r0 = (it % nb_pe)*rb_pe, r1 = std::min(r0 + rb_pe, n_embd);
                    const char * bd = (const char *) expert_data(l, l_il, wd, ke.e);
                    if (dot4 && (r1 - r0) % 4 == 0) {
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            for (int64_t r = r0; r < r1; r += 4) {
                                q2_dot4(n_ff, (const q2_block *) (bd + r*wd->nb[1]), wd->nb[1], kap.data() + p*nbf, kdy.data() + p*n_embd + r);
                            }
                        }
                        continue;
                    }
                    if (mt_d && ke.p1 - ke.p0 >= mt_min_d) {
                        for (int32_t p = ke.p0; p < ke.p1; p += 8) {
                            const int32_t pn = std::min<int32_t>(8, ke.p1 - p);
                            const void * ys[8];
                            float y[8];
                            for (int32_t q = 0; q < pn; ++q) {
                                ys[q] = kaq.data() + (p + q)*aq_row;
                            }
                            for (int64_t r = r0; r < r1; ++r) {
                                mt_d(n_ff, bd + r*wd->nb[1], ys, pn, y);
                                for (int32_t q = 0; q < pn; ++q) {
                                    kdy[(p + q)*n_embd + r] = y[q];
                                }
                            }
                        }
                        continue;
                    }
                    for (int64_t r = r0; r < r1; ++r) {
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            float * y = kdy.data() + p*n_embd + r;
                            if (fast) {
                                *y = q2_dot(n_ff, (const q2_block *) (bd + r*wd->nb[1]), kap.data() + p*nbf);
                            } else {
                                tr_d->vec_dot((int) n_ff, y, 0, bd + r*wd->nb[1], 0, kaq.data() + p*aq_row, 0, 1);
                            }
                        }
                    }
                }
            });
            prof_ph = l.pf_job ? 0 : 3;
            // the outputs lie in other cores' caches: 256-row runs let the hardware prefetch them (16 rows: 15.3 us per decode job,
            // 256: 5.4, i5-12400F). LLAMA_MOE_CPU_SUM_RB=<rows>
            static const int64_t rb_s = [] {
                const char * v = getenv("LLAMA_MOE_CPU_SUM_RB");
                return std::clamp<int64_t>((v ? atoll(v) : 256)/16*16, 16, 4096);
            }();
            const int64_t nb_s = (n_embd + rb_s - 1)/rb_s;
            pool_run([&](int) {
                for (int64_t it; (it = pool_next.fetch_add(1, std::memory_order_relaxed)) < nb_s; ) {
                    const int64_t r0 = it*rb_s, r1 = std::min(r0 + rb_s, n_embd);
                    for (const kexpert & ke : kexperts) {
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            float * o = outp + kpair_tok[p]*n_embd;
                            const float * y = kdy.data() + p*n_embd;
                            const float wp = l.w[kpair_wi[p]];
                            for (int64_t r = r0; r < r1; ++r) {
                                o[r] += wp*y[r];
                            }
                        }
                    }
                }
            });
        } else {
        // B: down rows per row block of the output, all pairs, so that no two threads add to the same output
        prof_ph = l.pf_job ? 0 : 2;
        pool_run([&](int) {
            for (int64_t it; (it = pool_next.fetch_add(1, std::memory_order_relaxed)) < nb_e; ) {
                const int64_t r0 = it*rb, r1 = std::min(r0 + rb, n_embd);
                for (const kexpert & ke : kexperts) {
                    const char * bd = (const char *) expert_data(l, l_il, wd, ke.e);
                    if (dot4 && (r1 - r0) % 4 == 0) {
                        // per output (token, row) the pairs still add in pair order
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            float* o = outp + kpair_tok[p]*n_embd;
                            const float wp = l.w[kpair_wi[p]];
                            for (int64_t r = r0; r < r1; r += 4) {
                                float y4[4];
                                q2_dot4(n_ff, (const q2_block *) (bd + r*wd->nb[1]), wd->nb[1], kap.data() + p*nbf, y4);
                                for (int j = 0; j < 4; ++j) {
                                    o[r + j] += wp*y4[j];
                                }
                            }
                        }
                        continue;
                    }
                    if (mt_d && ke.p1 - ke.p0 >= mt_min_d) {
                        // per output (token, row) the pairs still add in pair order
                        for (int32_t p = ke.p0; p < ke.p1; p += 8) {
                            const int32_t pn = std::min<int32_t>(8, ke.p1 - p);
                            const void * ys[8];
                            float y[8];
                            for (int32_t q = 0; q < pn; ++q) {
                                ys[q] = kaq.data() + (p + q)*aq_row;
                            }
                            for (int64_t r = r0; r < r1; ++r) {
                                mt_d(n_ff, bd + r*wd->nb[1], ys, pn, y);
                                for (int32_t q = 0; q < pn; ++q) {
                                    outp[kpair_tok[p + q]*n_embd + r] += l.w[kpair_wi[p + q]]*y[q];
                                }
                            }
                        }
                        continue;
                    }
                    for (int64_t r = r0; r < r1; ++r) {
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            float y;
                            if (fast) {
                                y = q2_dot(n_ff, (const q2_block *) (bd + r*wd->nb[1]), kap.data() + p*nbf);
                            } else {
                                tr_d->vec_dot((int) n_ff, &y, 0, bd + r*wd->nb[1], 0, kaq.data() + p*aq_row, 0, 1);
                            }
                            outp[kpair_tok[p]*n_embd + r] += l.w[kpair_wi[p]]*y;
                        }
                    }
                }
            }
        });
        prof_ph = 0;
        }
        if (bdb) {
            // prefill job: + w*b_down per pair, per output row block (no two threads add to the same output)
            pool_run([&](int) {
                for (int64_t it; (it = pool_next.fetch_add(1, std::memory_order_relaxed)) < nb_e; ) {
                    const int64_t r0 = it*rb, r1 = std::min(r0 + rb, n_embd);
                    for (const kexpert & ke : kexperts) {
                        const float * b = bdb + ke.e*n_embd;
                        for (int32_t p = ke.p0; p < ke.p1; ++p) {
                            float * o = outp + kpair_tok[p]*n_embd;
                            const float wp = l.w[kpair_wi[p]];
                            for (int64_t r = r0; r < r1; ++r) {
                                o[r] += wp*b[r];
                            }
                        }
                    }
                }
            });
        }
        if (hot_test && !l.pf_job) {
            t_hot[rep] += ggml_time_us() - tr0;
            n_hot += rep;
        }
        }
        if (l.pf_job) {
            return;
        }
        n_cpu_pairs += n_pairs;
        n_ph_kexp += kexperts.size();
        for (const kexpert & ke : kexperts) {
            n_ph_mt += mt_gu && ke.p1 - ke.p0 >= mt_min_gu;
        }
        prof_ph = 0;
        tp4 = ggml_time_us();
        t_ph[0] += tp0 - l.t_start; t_ph[1] += tp1 - tp0; t_ph[2] += tp2 - tp1; t_ph[3] += tp3 - tp2; t_ph[4] += tp4 - tp3;
        n_ph++;
        {
            static const bool lp = getenv("LLAMA_MOE_LAYER_PROF") && atoi(getenv("LLAMA_MOE_LAYER_PROF")) != 0;
            if (lp) {
                const size_t li = (size_t) (&l - layers.data());
                if (lprof.size() < layers.size()) lprof.resize(layers.size(), std::array<double, 7>{});
                auto & a = lprof[li];
                a[0] += tp0 - l.t_start; a[1] += tp1 - tp0; a[2] += tp2 - tp1; a[3] += tp3 - tp2; a[4] += tp4 - tp3;
                a[5] += l.cpu_experts.size(); a[6] += 1;
            }
        }
    }

    // worker thread: the weighted sum of the experts of layer l that the CPU computes, into l.out [n_embd, n_tokens]
    void compute_cpu(layer & l) {
        const int64_t n_tokens = l.pf_job ? l.pf_ntok : (int64_t) l.x.size()/n_embd;
        const int64_t n_used   = l.w.size()/std::max<int64_t>(n_tokens, 1);

        if (l.pf_job) {
            if (l.pf_x_wait) {
                ggml_backend_synchronize(pf_be.get());
                l.pf_x_wait = false;
            }
            if (pf_rows()) {
                const uint32_t * mask = (const uint32_t *) l.pf_flag->data + 4;   // prefill_plan
                for (int64_t t = 0; t < n_tokens; ++t) {
                    if (mask[t]) {
                        memset((float *) pf_out->data + t*n_embd, 0, n_embd*sizeof(float));
                    }
                }
            } else {
                memset(pf_out->data, 0, n_embd*n_tokens*sizeof(float));
            }
        } else {
            l.out.assign(n_embd*n_tokens, 0.0f);
        }
        const float * xp = l.pf_job ? (const float *) pf_x->data : l.x.data();
        float * outp = l.pf_job ? (float *) pf_out->data : l.out.data();
        if (l.cpu_experts.empty()) {
            l.t_job = ggml_time_us() - l.t_start;
            return;
        }
        if (l.up_wait) {
            // LLAMA_MOE_CPU_AFTER_UP: start after the layer's uploads are done
            const int64_t tw = ggml_time_us();
            int st;
            LC_SPIN_WHILE((st = up_state.load(std::memory_order_acquire)) == 0);
            if (st == 1) {
                ggml_backend_event_synchronize(up_ev);
            }
            t_after_up_us += ggml_time_us() - tw;
            n_after_up++;
        }
        const int64_t t0 = ggml_time_us();

        if (use_kernel) {
            compute_cpu_kernel(l, n_tokens, n_used);
            l.t_job   = ggml_time_us() - l.t_start;
            if (l.pf_job) {
                t_pf_job_us += l.t_job;
            } else {
                t_cpu_us += ggml_time_us() - t0;
            }
            return;
        }

        // the (token, expert) pairs of the experts the CPU computes
        const int32_t zero = groups[l.ig].n_slots;
        pair_tok.clear();
        pair_wi.clear();
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                const int32_t e = l.ids[t*n_used + k];
                if (e >= 0 && e < (int32_t) l.map_dev.size() && l.map_dev[e] == zero) {
                    pair_tok.push_back((int32_t) t);
                    pair_wi.push_back((int32_t) (t*n_used + k));
                }
            }
        }
        const int64_t n_pairs = pair_tok.size();

        cpu_graph & cg = get_cpu_graph(l, n_pairs);
        auto point = [](ggml_tensor * node, ggml_tensor * w) {
            if (node) {
                GGML_ASSERT(w && w->type == node->src[0]->type && ggml_are_same_shape(w, node->src[0]));
                node->src[0] = w;
            }
        };
        point(cg.mm_gate_up, l.gate_up);
        point(cg.mm_up,      l.up);
        point(cg.mm_gate,    l.gate);
        point(cg.mm_down,    l.down);
        ggml_tensor * x = cg.x, * sel = cg.sel, * y = cg.y;
        ggml_cgraph * gf = cg.gf;

        float   * xd = (float   *) x->data;
        int32_t * sd = (int32_t *) sel->data;
        for (int64_t p = 0; p < n_pairs; ++p) {
            memcpy(xd + p*n_embd, xp + (int64_t) pair_tok[p]*n_embd, n_embd*sizeof(float));
            sd[p] = l.ids[pair_wi[p]];
        }
        ggml_backend_graph_compute(cpu_backend.get(), gf);

        const float * yd = (const float *) y->data;
        for (int64_t p = 0; p < n_pairs; ++p) {
            const float w = l.w[pair_wi[p]];
            float * o = outp + (int64_t) pair_tok[p]*n_embd;
            const float * yp = yd + p*n_embd;
            for (int64_t i = 0; i < n_embd; ++i) {
                o[i] += w*yp[i];
            }
        }

        n_cpu_pairs += n_pairs;
        t_cpu_us    += ggml_time_us() - t0;
        l.t_job      = ggml_time_us() - l.t_start;
    }

    // hybrid mode: register the current graph's tensors of a cached layer
    ggml_tensor * set_hybrid_layer(int32_t il, ggml_tensor * cur, ggml_tensor * weights, llama_moe_cache::act_type act, float limit) {
        if (!hybrid || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layers[il].cpu_out == nullptr) {
            return nullptr;
        }
        layer & l = layers[il];
        if (cur == nullptr || act == llama_moe_cache::ACT_NONE || l.down == nullptr || !(l.gate_up || (l.up && l.gate)) ||
                !cpu_can(l, act)) {
            l.x_dev = nullptr;
            return nullptr;
        }
        l.x_dev = cur;
        l.w_dev = weights;
        l.act   = act;
        l.limit = limit;
        return l.cpu_out;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        {
            size_t pr = 0, ph = 0;
            for (const group & g : groups) { pr += g.lru.n_pair_routed; ph += g.lru.n_pair_hit; }
            if (pr > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: decode (token, expert) pairs: %zu routed, %zu found in VRAM (%.2f%%)\n", pr, ph, 100.0*ph/pr);
            }
        }
        if (has_hot) {
            LLAMA_LOG_INFO("llama_moe_cache: FP4 hot set: %zu hot lookups merged into their cold lookup (no second sync), %zu hot CPU jobs queued behind the cold one, %zu lookups wrote the split's masks, %zu hot lookups in their cold split\n",
                n_merged, n_queued, n_hmask, n_onesplit);
        }
        if (fetch) {
            const double nu = (double) std::max<size_t>(n_fetch_ubatches, 1);
            LLAMA_LOG_INFO("llama_moe_cache: GPU fetch: %zu decode ubatches, %zu experts read in place, %zu admitted; per ubatch: before the graph %.1f us, after it %.1f us, helper %.1f us\n",
                n_fetch_ubatches, n_fetch_inplace, n_fetch_admitted, t_fetch_us/nu, t_fetch_end_us/nu, t_fetch_helper_us/nu);
        }
        // one line per pool (layers of one expert layout): slots, slot size and decode hit rate
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            size_t slot_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                slot_bytes += t->ne[2] > 0 ? ggml_nbytes(t)/t->ne[2] : 0;
            }
            std::string ls;
            for (size_t k = 0; k < g.layers.size(); ++k) {
                ls += (k ? "," : "") + std::to_string(g.layers[k]);
            }
            LLAMA_LOG_INFO("llama_moe_cache: pool %zu: layers %s: %d slots of %.2f MiB (%.0f MiB), decode pairs %zu routed, %.2f%% in VRAM\n",
                ig, ls.c_str(), g.n_slots, slot_bytes/1048576.0, g.n_slots*slot_bytes/1048576.0, g.lru.n_pair_routed,
                g.lru.n_pair_routed ? 100.0*g.lru.n_pair_hit/g.lru.n_pair_routed : 0.0);
        }
        for (const group & g : groups) {
            if (g.lru.fr_on) {
                LLAMA_LOG_INFO("llama_moe_cache: fetch rule (use *= %.2f every %d windows, min %.2f, margin %.2f): %d slots per layer, %zu cached (%zu into free slots, %zu from other layers), %zu fetched but not cached (%zu in %d transient slots)\n",
                    g.lru.fr_d, g.lru.fr_every, g.lru.fr_min, g.lru.fr_mg, g.lru.fr_cap, g.lru.n_fr_admit, g.lru.n_fr_free, g.lru.n_fr_grow, g.lru.n_fr_reject, g.lru.n_transient, g.lru.t_n);
            }
            if (g.lru.freq_ld > 0.0) {
                LLAMA_LOG_INFO("llama_moe_cache: frequency cache (decay %.4f per step): %zu admitted misses colder than every resident, %zu of them uploaded to the %d transient slots, the rest on the CPU\n",
                    std::exp(-g.lru.freq_ld), g.lru.n_freq_rejected, g.lru.n_transient, g.lru.t_n);
            }
        }
        if (hybrid) {
            LLAMA_LOG_INFO("llama_moe_cache: hybrid: %zu missed experts (%zu token-expert pairs) computed by the CPU, %.1f us per pair\n",
                n_cpu_experts, n_cpu_pairs, n_cpu_pairs ? t_cpu_us/n_cpu_pairs : 0.0);
            if (tail_rank > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: tail skip (rank >= %d): %zu missed experts skipped\n", tail_rank, n_tail_skip);
            }
            if (n_inplace_calls > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: in-place reads: %zu missed experts in %zu layer calls (%.2f per call)\n", n_inplace, n_inplace_calls,
                    (double) n_inplace/n_inplace_calls);
            }
            if (hybrid_auto) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid auto share: %.2f at the end, %zu changes%s\n", hybrid_share, n_share_changes,
                    share_rule ? (" (rule, CPU " + std::to_string(rule_R_last).substr(0, 5) + " GB/s, link " + std::to_string(link_gbs).substr(0, 5) + " GB/s)").c_str() : "");
                LLAMA_LOG_INFO("llama_moe_cache: hybrid gate: %zu probes (%zu pairs cut by a decode break, %zu probes ended early), %zu decided off, %zu ubatches with the CPU path, %zu without, ends %s\n",
                    n_gate_probes, n_gate_void, n_gate_short, n_gate_off, n_ubatch_on, n_ubatch_off, gate_on ? "on" : "off");
                if (share_tune && share_rule) {
                    LLAMA_LOG_INFO("llama_moe_cache: hybrid share tuner: %zu trials, %zu moves, %d reversals, offset %+.1f at the end\n", n_tune_trials, n_tune_moves, tune_reversals, share_off);
                }
            }
            if (late_k > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: late pass: %zu calls, %zu experts uploaded on the second stream, %zu kept early (more than %d per token)\n",
                    n_late_calls, n_late, n_late_early, late_k);
            }
            if (flag_mode) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid flag mode: the GPU waited %.1f us per layer call for the CPU, %zu timeouts\n",
                    t_flag_wait_us/std::max<size_t>(n_flag_waits, 1), n_flag_timeouts);
            }
            if (guest) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid: the main thread joined %zu CPU job phases\n", n_guest_items);
            }
            if (n_hot > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: hot test: CPU job phases %.1f us cold, %.1f us hot (%zu jobs)\n", t_hot[0]/n_hot, t_hot[1]/n_hot, n_hot);
            }
            if (prof_n[1] > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: CPU prof: %zu decode jobs, %.2f experts and %.2f pairs per job\n",
                    prof_jobs, (double) prof_exp/std::max<size_t>(prof_jobs, 1), (double) prof_pairs/std::max<size_t>(prof_jobs, 1));
            }
            for (int ph = 1; ph <= 3; ++ph) {
                if (prof_n[ph] == 0) continue;
                const double n = (double) prof_n[ph];
                std::string lag, busy, idle;
                char b[32];
                for (int i = 0; i <= (int) helpers.size() && i < PROF_T; ++i) {
                    snprintf(b, sizeof(b), " %.1f", prof_lag[ph][i]/n);  lag  += b;
                    snprintf(b, sizeof(b), " %.1f", prof_busy[ph][i]/n); busy += b;
                    snprintf(b, sizeof(b), " %.1f", prof_idle[ph][i]/n); idle += b;
                }
                LLAMA_LOG_INFO("llama_moe_cache: CPU prof %s (%zu phases): wall %.1f us, last start %.1f us; per thread start:%s | work:%s | waits for the last:%s\n",
                    ph == 1 ? "gate/up" : ph == 2 ? "down" : "down sum", prof_n[ph], prof_wall[ph]/n, prof_lagmax[ph]/n, lag.c_str(), busy.c_str(), idle.c_str());
            }
            if (n_ph > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: hybrid CPU job phases (us per job): wake %.1f, prep %.1f, gate/up %.1f, act quant %.1f, down %.1f, post %.1f (%zu jobs)\n",
                    t_ph[0]/n_ph, t_ph[1]/n_ph, t_ph[2]/n_ph, t_ph[3]/n_ph, t_ph[4]/n_ph, t_ph[5]/n_ph, n_ph);
                if (ready_first) {
                    LLAMA_LOG_INFO("llama_moe_cache: CPU ready first: %zu jobs had experts still read from the drive, %.2f such experts per job\n",
                        n_rf_jobs, (double) n_rf_late/std::max<size_t>(n_rf_jobs, 1));
                }
                LLAMA_LOG_INFO("llama_moe_cache: hybrid CPU jobs: %.2f tokens per expert, %.1f%% of experts by the multi-token kernels\n",
                    n_ph_kexp ? (double) n_cpu_pairs/n_ph_kexp : 0.0, n_ph_kexp ? 100.0*n_ph_mt/n_ph_kexp : 0.0);
            }
            if (doorbell) {
                const double nd = std::max<size_t>(n_db_calls, 1);
                if (db_async > 0 || db_swap > 0) {
                if (db_swap > 0) {
                    if (db_split > 0) {
                        LLAMA_LOG_INFO("llama_moe_cache: doorbell miss split: %zu missed experts copied by the device, %zu computed by the CPU, share %.2f at the end\n", n_db_split, n_cpu_experts, cur_share());
                    }
                    LLAMA_LOG_INFO("llama_moe_cache: doorbell swap tier: %zu rounds, %zu swaps (%.1f per round), %zu device-planned calls, %zu deferred\n", n_sw_rounds, n_sw_swaps, n_sw_rounds ? (double) n_sw_swaps/n_sw_rounds : 0.0, n_dp_calls, sw_defer.size());
                }
                    LLAMA_LOG_INFO("llama_moe_cache: doorbell background admission: %zu claimed, %zu published, %zu dropped, %.0f us copying per call\n",
                        n_as_claimed, n_as_published, n_as_stale, n_db_calls ? t_as_copy_us/n_db_calls : 0.0);
                }
                LLAMA_LOG_INFO("llama_moe_cache: doorbell: %zu calls, host %.1f us per call, GPU waited %.1f us per call for the host, %zu timeouts\n",
                    n_db_calls, t_db_us/nd, t_db_gpu_wait_us/nd, n_db_timeouts);
            }
            const double n = std::max<size_t>(n_hybrid_calls, 1);
            LLAMA_LOG_INFO("llama_moe_cache: hybrid per layer call (us): sync %.1f, plan+uploads %.1f, until cpu_out %.1f, wait for CPU %.1f, CPU job %.1f (%zu calls)\n",
                t_sync_us/n, t_upload_us/n, t_gap_us/n, t_wait_us/n, t_cpu_us/n, n_hybrid_calls);
            for (size_t li = 0; li < lprof.size(); ++li) {
                const auto & a = lprof[li];
                if (a[6] == 0) continue;
                LLAMA_LOG_INFO("llama_moe_cache: layer prof %3zu: wake %.1f prep %.1f A %.1f A2 %.1f B %.1f us, %.2f CPU experts, %.0f jobs\n",
                    li, a[0]/a[6], a[1]/a[6], a[2]/a[6], a[3]/a[6], a[4]/a[6], a[5]/a[6], a[6]);
            }
            LLAMA_LOG_INFO("llama_moe_cache: plan+uploads split (us): plan %.1f, read-ahead and checks %.1f, wait for the CPU worker and lookahead %.1f, copies %.1f (%.2f MiB per call, %.2f GB/s)\n",
                t_up_plan_us/n, t_up_ensure_us/n, t_up_wait_us/n, t_up_copy_us/n, up_bytes/n/1048576.0, up_bytes/std::max(t_up_copy_us, 1.0)/1e3);
            if (up_order || (ready_first && arena_store)) {
                LLAMA_LOG_INFO("llama_moe_cache: upload order: %zu pieces with pages not in RAM copied last (%.2f per layer call)\n", n_up_late, n_up_late/n);
            }
            if (up_probe) {
                LLAMA_LOG_INFO("llama_moe_cache: upload probe: %.1f%% of %zu uploaded pages not in RAM when the copy started\n",
                    100.0*up_pages_out/std::max<size_t>(up_pages, 1), up_pages);
            }
        }
        if (willneed) {
            LLAMA_LOG_INFO("llama_moe_cache: willneed: %zu layer calls, %zu ranges, %.1f us per call\n",
                n_wn_calls, n_wn_ranges, t_wn_us/std::max<size_t>(n_wn_calls, 1));
        }
        if (cold_on) {
            LLAMA_LOG_INFO("llama_moe_cache: cold: %zu uploaded expert tensors marked cold\n", n_cold);
        }
        if (n_shadow_calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: shadow: %zu passes, %zu missed experts computed from RAM, %zu left out and read ahead, %zu cut by rank\n",
                n_shadow_calls, n_shadow_kept, n_shadow_dropped, n_shadow_cut);
            if (shadow_gpu_mode) {
                LLAMA_LOG_INFO("llama_moe_cache: GPU-only shadow: %zu uncached experts found in RAM (computed by the real pass), %zu read-ahead batches, %zu real-pass touches skipped while one ran\n",
                    n_shadow_ram, arena ? arena->n_bulk : 0, arena ? arena->n_bulk_skip : 0);
            }
        }
        if (arena) {
            const moe_arena & a = *arena;
            const double nr = std::max<size_t>(a.n_reads, 1);
            LLAMA_LOG_INFO("llama_moe_cache: arena: %zu calls, %zu hits, %zu reads (%.1f%% hit), %.1f GiB read, %.1f us per call, %.0f us and %.2f MiB per read, %zu not placed, %zu failed\n",
                a.n_calls, a.n_hits, a.n_reads, 100.0*a.n_hits/std::max<size_t>(a.n_hits + a.n_reads, 1), a.bytes/1073741824.0,
                a.t_us/std::max<size_t>(a.n_calls, 1), a.t_us/nr, a.bytes/nr/1048576.0, a.n_full, a.n_fail);
            if (a.n_cold_calls > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: arena: %zu demoted after their upload to VRAM; async reads %d: %zu waits for a part, %.1f us per layer call\n",
                    a.n_demoted, (int) a.async_reads, a.n_ready_waits.load(), a.t_ready_us.load()/(double) std::max<size_t>(a.n_calls, 1));
                LLAMA_LOG_INFO("llama_moe_cache: arena exclusive %d: %zu released after their upload, %zu VRAM victims copied back (%.1f GiB), %zu still here, %zu without a slot; verified %zu, %zu differ; early %zu (%.1f GiB), %zu GPU waits on the copy-backs\n",
                    (int) arena_excl, a.n_released, a.n_wb, wb_bytes/1073741824.0, a.n_wb_here, a.n_wb_full, a.n_verified, a.n_verify_bad,
                    n_wb_early, wb_early_bytes/1073741824.0, n_wb_gpu_waits);
                LLAMA_LOG_INFO("llama_moe_cache: arena prompt share: %zu calls, %zu hits, %zu reads (%.1f%% hit); decode: %zu hits, %zu reads (%.1f%% hit)\n",
                    a.n_cold_calls, a.n_cold_hits, a.n_cold_reads, 100.0*a.n_cold_hits/std::max<size_t>(a.n_cold_hits + a.n_cold_reads, 1),
                    a.n_hits - a.n_cold_hits, a.n_reads - a.n_cold_reads,
                    100.0*(a.n_hits - a.n_cold_hits)/std::max<size_t>(a.n_hits - a.n_cold_hits + a.n_reads - a.n_cold_reads, 1));
            }
            if (a.timing && a.tb_n > 0) {
                const double tb = std::max(a.tb_bytes, 1.0);
                LLAMA_LOG_INFO("llama_moe_cache: fault batches: %zu, %.0f us each; %zu with SSD reads: %.0f us and %.2f MiB each, %.2f GB/s inside them; bytes read at < 1 / 1-2 / 2-3 / >= 3 GB/s: %.0f / %.0f / %.0f / %.0f%%\n",
                    a.tb_n, a.tb_us/a.tb_n, a.tb_n_read, a.tb_us_read/std::max<size_t>(a.tb_n_read, 1), a.tb_bytes/std::max<size_t>(a.tb_n_read, 1)/1048576.0,
                    a.tb_bytes/std::max(a.tb_us_read, 1.0)/1e3, 100*a.tb_bytes_by_rate[0]/tb, 100*a.tb_bytes_by_rate[1]/tb, 100*a.tb_bytes_by_rate[2]/tb, 100*a.tb_bytes_by_rate[3]/tb);
            }
            if (arena_pred_on && !a.touch_only) {
                LLAMA_LOG_INFO("llama_moe_cache: arena prediction (LLAMA_MOE_ARENA_PRED=%d): %zu calls, %zu experts read ahead, %zu of them used by the next layer (%.1f%%); %zu reads not predicted (%.2f per call)\n",
                    fault_pred, a.n_pred_calls, a.n_pred, a.n_pred_used, 100.0*a.n_pred_used/std::max<size_t>(a.n_pred, 1),
                    a.n_pred_miss, (double) a.n_pred_miss/std::max<size_t>(a.n_pred_calls, 1));
            } else if (a.n_pred > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: fault prediction: %zu experts touched ahead, %zu of them missed by the next layer (%.1f%%)\n",
                    a.n_pred, a.n_pred_used, 100.0*a.n_pred_used/a.n_pred);
            }
            if (fault_auto) {
                LLAMA_LOG_INFO("llama_moe_cache: fault threads on for %.0f%% of %.0f s, %zu switches\n",
                    100.0*t_fault_on_us/std::max(t_fault_us, 1.0), t_fault_us/1e6, n_fault_switch);
            }
        }
        if (n_ce_calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: doorbell copy-engine uploads: %zu calls, %.1f us each, %.1f GB/s\n",
                n_ce_calls, t_ce_us/n_ce_calls, ce_bytes/std::max(t_ce_us, 1.0)/1e3);
        }
        if (preread) {
            LLAMA_LOG_INFO("llama_moe_cache: pre-read: %zu jobs, %zu experts, %.1f GiB read, %.1f us per job, %zu stopped by the next job\n",
                n_pr_jobs, n_pr_experts, pr_bytes/1073741824.0, t_pr_us/std::max<size_t>(n_pr_jobs, 1), n_pr_aborted);
            if (doorbell) {
                LLAMA_LOG_INFO("llama_moe_cache: pre-read (doorbell): %zu of %zu CPU experts had been pre-read (%.1f%%), %.1f%% of the pre-read experts used\n",
                    n_pr_used, n_pr_cpu, 100.0*n_pr_used/std::max<size_t>(n_pr_cpu, 1), 100.0*n_pr_used/std::max<size_t>(n_pr_experts, 1));
            }
        }
        if (fq_on) {
            LLAMA_LOG_INFO("llama_moe_cache: fetch rule idle-time copies: %zu predicted (%zu used, %.1f%%; %zu candidates failed the rule), %zu delayed admissions (%zu used, %.1f%%), %zu issued by the caller\n",
                n_fq_pred, n_fq_pred_used, 100.0*n_fq_pred_used/std::max<size_t>(n_fq_pred, 1), n_fq_skip, n_fq_idle, n_fq_idle_used,
                100.0*n_fq_idle_used/std::max<size_t>(n_fq_idle, 1), n_fq_self);
        }
        if (ea_on) {
            LLAMA_LOG_INFO("llama_moe_cache: early copy (LLAMA_MOE_EARLY): %zu requested, %zu copied, %zu used by an upload (%.1f%% of copied), "
                "%zu routed but given to the CPU, %zu not copied in time, %zu layers with no uncached prediction, %.1f us per issue\n",
                n_ea_req, n_ea_issued, n_ea_used, 100.0*n_ea_used/std::max<size_t>(n_ea_issued, 1), n_ea_routed_cpu, n_ea_late, n_ea_none,
                t_ea_issue_us/std::max<size_t>(n_ea_issued, 1));
        }
        if (la_backend) {
            LLAMA_LOG_INFO("llama_moe_cache: lookahead: %zu jobs, %zu experts prefetched, %zu used (%.1f%%), %zu stopped at the running layer, %zu cancelled, "
                "%.1f us per job, callbacks waited %.1f us in all, %zu stream waits\n", n_la_jobs, n_la_issued, n_la_useful, 100.0*n_la_useful/std::max<size_t>(n_la_issued, 1),
                n_la_skipped, n_la_cancelled, t_la_us/std::max<size_t>(n_la_jobs, 1), t_la_wait_us, n_la_joins);
            if (la_all) {
                LLAMA_LOG_INFO("llama_moe_cache: lookahead in decode without the CPU path (LLAMA_MOE_LOOKA_ALL): %zu of the jobs\n", n_la_all_jobs);
            }
        }
        if (cpu_after_up) {
            LLAMA_LOG_INFO("llama_moe_cache: CPU jobs after the uploads (LLAMA_MOE_CPU_AFTER_UP): %zu jobs waited %.1f us each\n", n_after_up, t_after_up_us/std::max<size_t>(n_after_up, 1));
        }
        if (pf && n_pf_layers > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: CPU threads moved off the main thread's core: %zu times\n", n_yc_moves.load());
            LLAMA_LOG_INFO("llama_moe_cache: prefill share: %.2f of the missed experts in batches that stage the used ones (last)\n", pf_share_used);
            LLAMA_LOG_INFO("llama_moe_cache: prefill share: %zu layer calls, %zu of %zu missed experts on the CPU (%zu pairs), CPU %.0f us per expert, GPU %.0f us per upload (last), "
                "per layer: plan %.0f us, CPU job %.0f us, GPU waited %.0f us, %zu mismatches, %zu experts read ahead by the fault threads\n",
                n_pf_layers, n_pf_cpu, n_pf_stream, n_pf_pairs, pf_c_us, pf_g_us, t_pf_plan_us/n_pf_layers, t_pf_job_us/n_pf_layers, t_pf_wait_us/n_pf_layers, n_pf_mismatch, n_pf_touch);
        }
        if (n_fk_calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: LLAMA_MOE_FETCHK: %llu calls, %llu experts copied by fetch_blobs\n", (unsigned long long) n_fk_calls, (unsigned long long) n_fk_blobs);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (lend_ig >= 0) {
            LLAMA_LOG_INFO("llama_moe_cache: slot lending: lent %zu times to prompt batches, %zu experts evicted (%zu copied back to the arena), %.1f ms per release + restore\n",
                n_flex_release, n_flex_evicted, n_flex_back, n_flex_release ? flex_us/1000.0/n_flex_release : 0.0);
            if (n_lend_hot_moved > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: slot lending, hot first (LLAMA_MOE_LEND_HOT): %zu experts moved out of the lent slots in VRAM, %zu colder ones evicted for them, %.1f ms per lend\n",
                    n_lend_hot_moved, n_lend_hot_evicted, n_flex_release ? lend_hot_us/1000.0/n_flex_release : 0.0);
            }
            if (od_banks) {
                LLAMA_LOG_INFO("llama_moe_cache: slot lending with KV on demand: %zu lends short of slots, %zu KV gives refused while lent\n",
                    n_od_lend_short, n_od_lent_refused);
            }
            if (n_refilled > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: slot lending: %zu experts (%.1f GB) refilled after the prompts, %.1f ms host; "
                    "%zu refill candidates from the prompts' tails\n", n_refilled, refill_bytes/1e9, refill_us/1000.0, n_tail_keys);
            }
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size,
        const std::map<ggml_backend_dev_t, size_t> & dev_budget, size_t flex_size, size_t flex_extra, size_t flex_need) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, dev_budget, flex_size, flex_extra, flex_need)) {
}

bool llama_moe_cache::flex_ok(ggml_backend_buffer_type_t buft) {
    auto on = [](const char * v) { const char * e = getenv(v); return e && atoi(e) != 0; };
    // frequency victims only when LLAMA_MOE_VRAM_FREQ is a decay in (0, 1): "0" (LRU) and "auto" keep slot lending (2026-12-08:
    // any set value turned lending off, so LLAMA_MOE_VRAM_FREQ=0 cost 1.3 GB of cache on pcbox)
    auto freq_on = []() { const char * e = getenv("LLAMA_MOE_VRAM_FREQ"); const double d = e ? atof(e) : 0.0; return d > 0.0 && d < 1.0; };
    const char * f = getenv("LLAMA_MOE_FLEX");
    if (f && atoi(f) == 0) {
        return false;
    }
    // (the hot list is fine: it fills VRAM slots at load, before the lent slots are chosen, and its background warm only
    // advises the kernel about host pages)
    // LLAMA_MOE_DB_FLEX=1: lending with doorbell mode too (prompts take the copy-callback path, the doorbell serves batches of
    // <= 8 tokens; db_service and flex_release / flex_restore both hold mtx; the GPU gets its slots from each answer)
    // (DB_FLEX also covers the doorbell pre-read: it only reads host memory)
    if ((on("LLAMA_MOE_DOORBELL") && !on("LLAMA_MOE_DB_FLEX")) || on("LLAMA_MOE_SHADOW") || on("LLAMA_MOE_GPU_FETCH") || on("LLAMA_MOE_LATE") ||
        on("LLAMA_MOE_LOOKA") || (on("LLAMA_MOE_PREREAD") && !on("LLAMA_MOE_DB_FLEX")) || freq_on()) {
        return false;
    }
    // the banks need a VMM buffer (ggml-cuda); without one the cache is sized for the full ubatch's compute buffers, as before
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fchunk = reg ? (size_t (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_chunk") : nullptr;
    return fchunk && fchunk(buft) > 0;
}

bool   llama_moe_cache::experts_resident() const { return pimpl->experts_resident(); }
size_t llama_moe_cache::flex_size() const { return pimpl->lend_ig >= 0 ? pimpl->flex_bytes : 0; }
uint32_t llama_moe_cache::pool_fit(int64_t n_tokens) const { return pimpl->pool_fit(n_tokens); }
size_t llama_moe_cache::flex_lendable() const { return pimpl->flex_lendable(); }
bool   llama_moe_cache::stream_mapped_ok() const { return pimpl->stream_mapped_ok(); }
bool   llama_moe_cache::stream_file_ok() const { return pimpl->stream_file_ok(); }
bool   llama_moe_cache::flex_in() const   { return pimpl->lend_ig >= 0 && !pimpl->lend_out; }
void   llama_moe_cache::flex_release(size_t want) { pimpl->flex_release(want); }
size_t llama_moe_cache::vram_give(size_t bytes) { return pimpl->vram_give(bytes); }
size_t llama_moe_cache::vram_take(size_t bytes) { return pimpl->vram_take(bytes); }
void   llama_moe_cache::flex_restore()    { pimpl->flex_restore(); }
void   llama_moe_cache::refill_step(int64_t n_tokens) { pimpl->refill_step(n_tokens); }

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

int32_t llama_moe_cache::zero_slot(int32_t il) const {
    return pimpl->zero_slot(il);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph) || (pimpl->hybrid && pimpl->copy_out(backend, src, dst));
}

bool llama_moe_cache::hybrid_configured() const {
    return pimpl->hybrid;
}

bool llama_moe_cache::lookahead_all() const {
    return pimpl->la_all && pimpl->la_backend != nullptr;
}

bool llama_moe_cache::hybrid_enabled() const {
    return pimpl->hybrid && (!pimpl->hybrid_auto || pimpl->path_on || pimpl->store_gate_path()) && !pimpl->shadow_gpu && !pimpl->fetch;
}

bool llama_moe_cache::set_shadow(bool on) {
    impl & p = *pimpl;
    // LLAMA_MOE_SHADOW_FORCE=1 (debugging): also while the fault threads are off
    static const bool force = getenv("LLAMA_MOE_SHADOW_FORCE") && atoi(getenv("LLAMA_MOE_SHADOW_FORCE")) != 0;
    const bool ok = p.hybrid && p.arena && p.arena->touch_only && p.arena->no_wait && (force || !p.fault_auto || p.fault_on);
    if (p.shadow_gpu_mode) {
        // the graph changes both ways (device slot maps, no hybrid path), so it is rebuilt
        if (on && ok) {
            p.shadow_gpu_begin();
            p.shadow_gpu   = true;
            p.gate_changed = true;
            p.gate_on      = true; // the real passes keep the CPU path (the gate is skipped once shadows run)
            p.path_on      = true;
            p.n_shadow_calls++;
            return true;
        }
        if (!on && p.shadow_gpu) {
            p.shadow_gpu_end();
            p.shadow_gpu   = false;
            p.gate_changed = true;
        }
        return false;
    }
    p.shadow = on && ok;
    if (p.shadow) {
        p.n_shadow_calls++;
        if (!p.gate_on || !p.path_on) {
            p.gate_on      = true;
            p.path_on      = true;
            p.gate_changed = true;
        }
    }
    return p.shadow;
}

ggml_tensor * llama_moe_cache::fetch_slot_map(int32_t il, int64_t n_tokens) const {
    return pimpl->fetch_slot_map(il, n_tokens);
}

void llama_moe_cache::fetch_register_ids(int32_t il, ggml_tensor * ids) const {
    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {
        pimpl->layers[il].fetch_ids = ids;
    }
}

bool llama_moe_cache::skip_slots(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].ig < 0) {
        return false;
    }
    return pimpl->skip_ok(pimpl->backend(il));
}

void llama_moe_cache::set_merge_ids(int32_t il, ggml_tensor * ids, bool host_mask) const {
    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {
        pimpl->layers[il].mg_ids = ids;
        pimpl->layers[il].hm = host_mask;
    }
}

ggml_tensor * llama_moe_cache::hot_slots(int32_t il) const {
    return host_masks(il) && pimpl->one_split(il) ? pimpl->layers[il].hm_dev : nullptr;
}

bool llama_moe_cache::host_masks(int32_t il) const {
    const auto & p = *pimpl;
    if (!p.has_hot || !p.hybrid || il < 0 || il >= (int32_t) p.layers.size() || p.layers[il].ig < 0 || il >= (int32_t) p.excl.size() ||
            p.excl[il].empty()) {
        return false;
    }
    static const bool on = !getenv("LLAMA_MOE_HMASK") || atoi(getenv("LLAMA_MOE_HMASK")) != 0;
    // the modes that read the lookup ids elsewhere (late pass, lookahead, doorbell, GPU fetch) keep the device masks
    return on && p.late_k == 0 && p.la_backend == nullptr && !p.doorbell && !p.fetch_mode && pimpl->skip_ok(p.backend(il));
}

void llama_moe_cache::fetch_begin(int64_t n_tokens) {
    pimpl->yc_note_main();
    pimpl->fetch_begin(n_tokens);
}

void llama_moe_cache::fetch_end() {
    pimpl->fetch_end();
}

ggml_tensor * llama_moe_cache::shadow_slot_map(int32_t il) const {
    return pimpl->shadow_slot_map(il);
}

void llama_moe_cache::shadow_register_ids(int32_t il, ggml_tensor * ids) const {
    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {
        pimpl->layers[il].shadow_ids = ids;
    }
}

// a change counter, each context its own last seen value: with a cache shared by the MTP draft context, a flag taken by the
// draft context first left the target's graph unchanged (2026-12-19: the gate's "on" never reached the target, 2 of 1010 ubatches)
bool llama_moe_cache::take_graph_change(uint64_t & seen) const {
    if (pimpl->gate_changed) {
        pimpl->gate_gen++;
        pimpl->gate_changed = false;
    }
    const bool res = seen != pimpl->gate_gen;
    seen = pimpl->gate_gen;
    return res;
}

ggml_tensor * llama_moe_cache::set_hybrid_layer(int32_t il, ggml_tensor * cur, ggml_tensor * weights, act_type act, float limit) const {
    return pimpl->set_hybrid_layer(il, cur, weights, act, limit);
}

ggml_tensor * llama_moe_cache::doorbell_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids, ggml_tensor * x, ggml_tensor * w, int64_t n_tokens, int64_t n_used) const {
    return pimpl->doorbell_slots(ctx, il, ids, x, w, n_tokens, n_used);
}

int llama_moe_cache::late_k(int32_t il, int64_t n_tokens) const {
    const auto & p = *pimpl;
    if (p.late_k <= 0 || n_tokens > 8 || il < 0 || il >= (int32_t) p.layers.size() || p.layers[il].l_slots == nullptr) {
        return 0;
    }
    return p.late_k;
}

ggml_tensor * llama_moe_cache::late_barrier(ggml_context * ctx, int32_t il, ggml_tensor * x) const {
    const auto & p = *pimpl;
    const auto & l = p.layers[il];
    pimpl->layers[il].late_graph = true;
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    if (l.db_out != nullptr) {
        // doorbell: the op uploads the late experts on a second stream; this join waits for them
        l.db_out->op_params[3] = 1;
        return ggml_host_add(ctx, x, nullptr, (uint32_t *) l.db->data);
    }
    return ggml_host_add(ctx, x, (const float *) p.lt_zero[p.groups[l.ig].id]->data, (uint32_t *) l.l_flag->data);
}

ggml_tensor * llama_moe_cache::late_slots(ggml_context * ctx, int32_t il, int64_t n_tokens) const {
    const auto & p = *pimpl;
    const auto & l = p.layers[il];
    if (l.db_out != nullptr) {
        const int64_t off = ((ggml_nelements(l.db_out) - GGML_MOE_DB_SCRATCH(p.db_max_fill, p.late_k) + 1) & ~1) + GGML_MOE_DB_LATE_OFF(p.db_max_fill);
        return ggml_view_2d(ctx, l.db_out, p.late_k, n_tokens, p.late_k*sizeof(int32_t), off*sizeof(int32_t));
    }
    ggml_tensor * t = l.l_slots;
    return ggml_view_2d(ctx, t, p.late_k, n_tokens, p.late_k*sizeof(int32_t), 0);
}

ggml_tensor * llama_moe_cache::late_weights(ggml_context * ctx, int32_t il, int64_t n_tokens, ggml_tensor * w) const {
    const auto & p = *pimpl;
    const auto & l = p.layers[il];
    if (l.db_out != nullptr) {
        // the ranks follow the late slots [8*K]: the late experts' router weights by rank, [1, K, n_tokens]
        const int64_t off = ((ggml_nelements(l.db_out) - GGML_MOE_DB_SCRATCH(p.db_max_fill, p.late_k) + 1) & ~1) + GGML_MOE_DB_LATE_OFF(p.db_max_fill) + 8*p.late_k;
        ggml_tensor * r = ggml_view_2d(ctx, l.db_out, p.late_k, n_tokens, p.late_k*sizeof(int32_t), off*sizeof(int32_t));
        return ggml_get_rows(ctx, ggml_reshape_3d(ctx, w, 1, ggml_nelements(w)/n_tokens, n_tokens), r);
    }
    ggml_tensor * t = l.l_w;
    return ggml_view_3d(ctx, t, 1, p.late_k, n_tokens, sizeof(float), p.late_k*sizeof(float), 0);
}

ggml_tensor * llama_moe_cache::hybrid_add(ggml_context * ctx, int32_t il, ggml_tensor * moe_out) const {
    return pimpl->hybrid_add(ctx, il, moe_out);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, int64_t e0, const void ** src) {
    return pimpl->copy_experts(backend, w, dst, e, last, e0, src);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf || d.buf_size > 0) {
            res[d.buft] += d.buf_size;   // with slot lending, d.buf_size includes the banks' VMM buffer
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

bool llama_moe_cache::prefill_enabled(int64_t n_tokens) const {
    return pimpl->prefill_enabled(n_tokens);
}

void llama_moe_cache::disable_prefill_share() {
    if (pimpl->pf) {
        LLAMA_LOG_INFO("llama_moe_cache: no hybrid prefill share without op offload\n");
    }
    pimpl->pf = false;
}

ggml_tensor * llama_moe_cache::set_prefill_layer(int32_t il, ggml_tensor * x, ggml_tensor * w, const ggml_tensor * ids, act_type act, float limit, ggml_tensor * pred) const {
    return pimpl->set_prefill_layer(il, x, w, ids, act, limit, pred);
}

const ggml_tensor * llama_moe_cache::prefill_pred(const ggml_tensor * w) const {
    const auto it = pimpl->bindings.find(w);
    return it == pimpl->bindings.end() ? nullptr : pimpl->layers[it->second.il].p_pred;
}

ggml_tensor * llama_moe_cache::prefill_add(ggml_context * ctx, int32_t il, ggml_tensor * moe_out) const {
    return pimpl->prefill_add(ctx, il, moe_out);
}

bool llama_moe_cache::stream_reads_ok() const {
    return pimpl->stream_reads_ok();
}

bool llama_moe_cache::stream_file_range(const ggml_tensor * w, int64_t e, int64_t n, int & fd, uint64_t & a0, size_t & len, size_t & skip) const {
    return pimpl->stream_file_range(w, e, n, fd, a0, len, skip);
}

int64_t llama_moe_cache::stream_prefetch(const ggml_tensor * w, bool fresh) {
    return pimpl->stream_prefetch(w, fresh);
}

void llama_moe_cache::prefill_arena(const ggml_tensor * w, const std::vector<bool> & used) {
    pimpl->prefill_arena(w, used);
}

const uint8_t * llama_moe_cache::arena_expert(const ggml_tensor * w, int64_t e) const {
    return pimpl->arena_expert(w, e);
}

void llama_moe_cache::prompt_tail(const ggml_tensor * w, const int32_t * ids, int64_t n_used, int64_t n_tok, size_t nb0, size_t nb1, int32_t ub) {
    pimpl->prompt_tail(w, ids, n_used, n_tok, nb0, nb1, ub);
}

bool llama_moe_cache::prefill_plan(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * ids, std::vector<int32_t> & ids_data, std::vector<bool> & used, const std::vector<uint8_t> * staged, bool link_busy) {
    pimpl->pf_link_busy = link_busy;
    return pimpl->prefill_plan(backend, w, ids, ids_data, used, staged);
}

void llama_moe_cache::prefill_read(ggml_backend_t backend, const ggml_tensor * w, bool rest) {
    pimpl->prefill_read(backend, w, rest);
}

ggml_tensor * llama_moe_cache::next_router(int32_t il) const {
    return pimpl->next_router(il);
}

void llama_moe_cache::expert_sources(ggml_backend_t backend, const ggml_tensor * w, std::vector<const uint8_t *> & src, std::vector<uint8_t> & dev) {
    pimpl->expert_sources(backend, w, src, dev);
}

int32_t llama_moe_cache::prefill_max_rows(double * share) const {
    *share = pimpl->pf_fixed >= 0.0 ? pimpl->pf_fixed : pimpl->pf_share_used;
    return pimpl->pf ? pimpl->pf_maxt_used : 0;
}

ggml_tensor * llama_moe_cache::lookahead_router(int32_t il, ggml_tensor ** bias, int * k) const {
    return pimpl->lookahead_router(il, bias, k);
}

void llama_moe_cache::set_lookahead_layer(int32_t il, ggml_tensor * pred) const {
    pimpl->set_lookahead_layer(il, pred);
}

// large-batch expert chunks

llama_moe_chunks::llama_moe_chunks(const llama_model & model, const std::vector<ggml_backend_t> & backends, int32_t n, bool any_backend) {
    const size_t n_layers = llama_moe_cache_n_model_layers(model);
    ggml_init_params params = {
        /*.mem_size   =*/ n_layers*8*n*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx.reset(ggml_init(params));
    if (!ctx) {
        throw std::runtime_error("failed to create the MoE chunk context");
    }
    // a probe of the large-batch op: the backend must accept a range's MUL_MAT_ID (out-of-range ids, GGML_MUL_MAT_ID_RANGED_PARAM)
    ggml_init_params probe_params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr probe_ctx(ggml_init(probe_params));
    const int64_t n_used = 8; // any count: the support depends on the type and the batch
    auto supported = [&](ggml_backend_t backend, ggml_tensor * view) {
        ggml_tensor * b   = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, view->ne[0], n_used, 32);
        ggml_tensor * ids = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_used, 32);
        ggml_tensor * op  = ggml_mul_mat_id(probe_ctx.get(), view, b, ids);
        op->op_params[GGML_MUL_MAT_ID_RANGED_PARAM] = 1;
        const bool ok = ggml_backend_supports_op(backend, op);
        ggml_reset(probe_ctx.get());
        return ok;
    };
    size_t n_w = 0, n_skip = 0;
    for (size_t il = 0; il < n_layers; ++il) {
        const auto it_be = std::find_if(backends.begin(), backends.end(), [&](ggml_backend_t b) { return ggml_backend_get_device(b) == model.dev_layer(il); });
        if (it_be == backends.end() || ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        // only backends that check the mark: the others would write the out-of-range pairs
        const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(model.dev_layer(il)));
        if (strcmp(reg, "CUDA") != 0 && !(any_backend && strcmp(reg, "ROCm") == 0)) {
            continue;
        }
        // FP4 hot set: the hot tensors too (the hot pass's ranges upload only the hot experts a large batch uses)
        std::vector<ggml_tensor *> ws = llama_moe_cache_layer_experts(model.layers[il]);
        for (ggml_tensor * h : { model.layers[il].ffn_gate_exps_hot, model.layers[il].ffn_up_exps_hot, model.layers[il].ffn_down_exps_hot }) {
            if (h != nullptr) {
                ws.push_back(h);
            }
        }
        for (ggml_tensor * w : ws) {
            // no data: a context of a model loaded without allocation (the -fit estimate), views need the weights' memory;
            // quantized only: CUDA multiplies those with MMQ, which skips out-of-range ids (f16/bf16 experts take other paths)
            if (!llama_moe_cache_is_host_weight(w) || w->data == nullptr || !ggml_is_quantized(w->type) || w->ne[2] < n) {
                continue;
            }
            std::vector<ggml_tensor *> chunks;
            for (int32_t k = 0; k < n; ++k) {
                const int64_t e0 = w->ne[2]*k/n, e1 = w->ne[2]*(k + 1)/n;
                ggml_tensor * t = ggml_view_3d(ctx.get(), w, w->ne[0], w->ne[1], e1 - e0, w->nb[1], w->nb[2], e0*w->nb[2]);
                ggml_format_name(t, "%s.c%d", w->name, k);
                ggml_backend_view_init(t);
                chunks.push_back(t);
            }
            if (!supported(*it_be, chunks[0])) {
                n_skip++;
                continue;
            }
            entry & en = views[w];
            en.backend = *it_be;
            for (int32_t k = 0; k < n; ++k) {
                src[chunks[k]] = { w, w->ne[2]*k/n };
            }
            en.chunks = std::move(chunks);
            n_w++;
        }
    }
    if (n_w > 0 || n_skip > 0) {
        LLAMA_LOG_INFO("llama_moe_chunks: large batches multiply %zu host expert tensors in %d expert ranges (%zu not supported)\n", n_w, n, n_skip);
    }
}

const std::vector<ggml_tensor *> & llama_moe_chunks::get(const ggml_tensor * w, ggml_backend_t * backend) const {
    static const std::vector<ggml_tensor *> none;
    const auto it = views.find(w);
    if (it == views.end()) {
        return none;
    }
    *backend = it->second.backend;
    return it->second.chunks;
}

const ggml_tensor * llama_moe_chunks::chunk_of(const ggml_tensor * view, int64_t * e0) const {
    const auto it = src.find(view);
    if (it == src.end()) {
        return nullptr;
    }
    *e0 = it->second.second;
    return it->second.first;
}
