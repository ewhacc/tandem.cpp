#include "llama-context.h"
#include "llama-prof.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-kv-cache.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <atomic>
#include <map>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// host-to-device link speed in GB/s: 64 MiB from pinned host memory, best of 5 after a warm-up (an idle GPU's link clocks down);
// 0: unknown. Measured before the MoE cache exists (its own probe, probe_link, runs later and also feeds the CPU share rule)
static double lc_probe_link(ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_type_t db = ggml_backend_dev_buffer_type(dev);
    const size_t nb = (size_t) 64 << 20;
    ggml_backend_buffer_ptr h(hb ? ggml_backend_buft_alloc_buffer(hb, nb) : nullptr);
    ggml_backend_buffer_ptr d(h && db ? ggml_backend_buft_alloc_buffer(db, nb) : nullptr);
    if (!h || !d) {
        return 0.0;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) nb);
    if (ggml_backend_tensor_alloc(d.get(), t, ggml_backend_buffer_get_base(d.get())) != GGML_STATUS_SUCCESS) {
        return 0.0;
    }
    void * src = ggml_backend_buffer_get_base(h.get());
    memset(src, 0, nb);
    double best = 0.0;
    for (int rep = 0; rep < 6; ++rep) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_tensor_set(t, src, 0, nb);
        const double gbs = nb/(double) std::max<int64_t>(1, ggml_time_us() - t0)/1e3;
        best = rep > 0 ? std::max(best, gbs) : 0.0;
    }
    return best;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE || model.arch == LLM_ARCH_NEMOCHONK ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // LLAMA_MTP_SHARE_CACHE=1 (experiment): the MTP draft context uses the target context's expert cache, so the MTP layer's
    // experts compete for the same VRAM slots as the other layers' (PolyStrata's one pool). Needs the MTP experts outside VRAM
    // (LLAMA_MTP_EXPS_GPU=0) to have anything to cache
    {
        static const bool share = getenv("LLAMA_MTP_SHARE_CACHE") && atoi(getenv("LLAMA_MTP_SHARE_CACHE")) != 0;
        if (share && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr) {
            moe_cache_src = params.ctx_other;
            mc = params.ctx_other->mc;
        }
    }

    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        mtp_tgt = params.ctx_other;
    }

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // layer-major prompts by default (LLAMA_LAYER_MAJOR unset; 0: off, N: N-layer windows): DeepSeek-V4.1 and Qwen3.8, the MoE cache sized
    // automatically, -b / -ub left at their defaults, one GPU, and host experts over the RAM (each prompt ubatch reads most of
    // them from the SSD). The prompt is one decode call (n_batch = n_ctx: every expert read once per prompt), with layer
    // streaming forced and its SSD reads on; where two staged layers do not fit beside the cache (DS4.1 IQ2_XS on 16 GB): one
    // staging buffer, ubatch 1536 and nearly the whole cache lent (pcbox 64 GB + 5070 Ti, 16k prompt: 294 -> 75 s cold)
    // decided per context, but only where the user left LLAMA_LAYER_MAJOR unset at the first context (the switches set here are
    // ours, refreshed for each context); not for no-alloc contexts (the fit probe: it would set them before the real one)
    static const bool lm_user = getenv("LLAMA_LAYER_MAJOR") != nullptr;
    if (!lm_user && !model.no_alloc() && getenv("LLAMA_MOE_UBATCH_AUTO") && params.moe_cache_size == SIZE_MAX &&
            (model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_QWEN4EXP) && cparams.causal_attn &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        size_t host = 0, biggest = 0;
        for (const auto & ly : model.layers) {
            size_t lb = 0;
            for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
                if (t && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                    lb += ggml_nbytes(t);
                }
            }
            host += lb;
            biggest = std::max(biggest, lb);
        }
        std::vector<ggml_backend_dev_t> gpus_l;
        for (const auto & d : model.devices) {
            if (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus_l.push_back(d.dev);
            }
        }
        const size_t ram = llama_moe_ram_limit();
        size_t free = 0, total = 0;
        if (gpus_l.size() == 1) {
            ggml_backend_dev_memory(gpus_l[0], &free, &total);
        }
        // the experts the GPU cannot hold (free VRAM as its estimate) over the RAM: the arena's store mode, whose SSD reads layer
        // streaming overlaps. Not when the RAM holds them (pcbox1 5090 + 128 GB, DS4.1 IQ2_XS, 111 of 126 GiB: page-cache mode,
        // the streamed layers fault from the mapping: 16k 65.1 s vs 43.0 token-major at ubatch 8192)
        // plus a margin for what else the RAM holds (the arena's reserve, the OS): Qwen3.8 IQ3_S on 32 GB + 16 GB sits at the edge
        // (46.8 - ~15.4 free vs 31.4 GiB) and the bare test flipped with a few MiB of free VRAM (pcbox lc-head-p32-qv: off, 16k
        // 59.4 s vs ~17-23 s on); pcbox1 DS4.1 (111 + 9.9 < 126) stays off
        const size_t lm_margin = ((size_t) 2 << 30) + ram/16;
        const bool lm_fire = gpus_l.size() == 1 && ram > 0 && host > free && host - free + lm_margin > ram;
        if (gpus_l.size() == 1 && ram > 0 && !lm_fire) {
            LLAMA_LOG_INFO("%s: layer-major prompts: off (%.1f GiB of host experts - %.1f GiB free VRAM + %.1f GiB margin <= %.1f GiB of RAM)\n",
                __func__, host/1073741824.0, free/1073741824.0, lm_margin/1073741824.0, ram/1073741824.0);
        }
        // each switch only when the user did not set it before the first context (snapshot), then ours to refresh
        static const std::map<std::string, bool> user_set = [] {
            std::map<std::string, bool> m;
            for (const char * k : { "LLAMA_MOE_STREAM", "LLAMA_MOE_STREAM_READ", "LLAMA_MOE_STREAM_BUFS", "LLAMA_MOE_LEND_KEEP",
                    "LLAMA_MOE_STREAM_MIN", "LLAMA_MOE_STREAM_USED", "LLAMA_LM_CARRY_VRAM_MIB", "LLAMA_LM_ASYNC_CARRY",
                    "LLAMA_LM_CARRY_F16", "LLAMA_LM_INPUT_CACHE_MIB" }) {
                m[k] = getenv(k) != nullptr;
            }
            return m;
        }();
        const auto set = [&](const char * k, const char * v) {
            const auto it = user_set.find(k);
            if (it != user_set.end() && it->second) {
                return;
            }
#if defined(_WIN32)
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        if (lm_fire) {
            const bool small = 2*biggest + ((size_t) 2 << 30) >= free/2;
            set("LLAMA_LAYER_MAJOR", "1");
            set("LLAMA_MOE_STREAM", "2");
            set("LLAMA_MOE_STREAM_READ", "1");
            if (small) {
                // Windows, experts in a file mapping the RAM cannot hold: a layer's upload is its SSD read (stream_file_ok), so a second buffer lets
                // the reads overlap the compute (3060 Ti 8 GB, 16 GB of RAM: 22k prompt 25 -> 15 s). Elsewhere the worker reads ahead into RAM
#if defined(_WIN32)
                const bool two = model.arch == LLM_ARCH_QWEN4EXP && host + ((size_t) 2 << 30) > ram && 4*biggest < free;
#else
                const bool two = false;
#endif
                set("LLAMA_MOE_STREAM_BUFS", two ? "2" : "1");
                set("LLAMA_MOE_LEND_KEEP", "2");
                const int ub = getenv("LLAMA_LM_UBATCH") ? std::max(32, atoi(getenv("LLAMA_LM_UBATCH"))) : 1536;
                cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, ub);
                if (ub <= 1024) {
                    set("LLAMA_MOE_STREAM_MIN", "512");
                }
            }
            cparams.n_batch = cparams.n_ctx;
            LLAMA_LOG_INFO("%s: layer-major prompts (%.1f GiB of host experts, %.1f GiB free VRAM, %.1f GiB of RAM): batch %u, ubatch %u%s (LLAMA_LAYER_MAJOR=0: off)\n",
                __func__, host/1073741824.0, free/1073741824.0, ram/1073741824.0, cparams.n_batch, cparams.n_ubatch, small && atoi(getenv("LLAMA_MOE_STREAM_BUFS")) == 1 ? ", one staging buffer" : "");
        }
        // the RAM holds the experts, but the link is slow (PCIe 4.0 x8 and below): a token-major prompt streams nearly every expert
        // once per ubatch and waits for the link, a layer-major one streams them once per prompt. Qwen4 UD-Q4_K_XL, 5060 Ti 16 GB
        // on PCIe 4.0 x4 (7 GB/s), 2026-12-23: 32k prompt 1964 -> 2780 tok/s, 6k 7805 -> 11400, decode the same. The carries stay in
        // VRAM lent from the cache, as F32: exact (KLD 0 vs token-major); LLAMA_LM_CARRY_F16=1 halves them (decode +2%, KLD 0.017). LLAMA_LM_UBATCH=N (default 2048)
        // Any link since 2026-12-24, with the ubatches' inputs kept on the device (LLAMA_LM_INPUT_CACHE_MIB): 5070 Ti at 25 GB/s, 16k first token 3.20 ->
        // 2.98 s, 6k 1.38 -> 1.26, decode the same (without the input cache token-major won there). LLAMA_LM_LINK_MAX=<GB/s>: only below that link speed, 0: off
        // NVIDIA only: 7900 XTX at 12.9 GB/s, 2026-12-24: 16k first token 7.9 -> 9.7 s, decode -3%
        const double link_max = getenv("LLAMA_LM_LINK_MAX") ? atof(getenv("LLAMA_LM_LINK_MAX")) : 1e6;
        if (!lm_fire && gpus_l.size() == 1 && host > 0 && link_max > 0.0 && model.arch == LLM_ARCH_QWEN4EXP &&
                strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(gpus_l[0])), "CUDA") == 0) {
            const double link = lc_probe_link(gpus_l[0]);
            if (link > 0.0 && link < link_max) {
                set("LLAMA_LAYER_MAJOR", "1");
                set("LLAMA_MOE_STREAM", "2");
                set("LLAMA_MOE_LEND_KEEP", "2");
                set("LLAMA_LM_CARRY_VRAM_MIB", "2000");
                set("LLAMA_LM_ASYNC_CARRY", "1");
                set("LLAMA_LM_CARRY_F16", "0");
                set("LLAMA_LM_INPUT_CACHE_MIB", "512");
                const int ub = getenv("LLAMA_LM_UBATCH") ? std::max(32, atoi(getenv("LLAMA_LM_UBATCH"))) : 2048;
                // streaming a layer for 600-1000 tokens is slower than copying the experts they use (5070 Ti: 0.84 vs 0.66 s); ubatches of
                // 1024 and below are streamed only with a lower threshold
                set("LLAMA_MOE_STREAM_MIN", ub <= 1024 ? "512" : "1024");
                // prompts of one batch of 513 to 2048 tokens: only the experts they use, copied ahead (stream_used_on), 2026-12-28: ~950 tokens
                // 0.61 -> 0.36 s on the 5070 Ti, 1.48 -> 0.59 s on the 5060 Ti at PCIe 4.0 x4; fewer slots lent, so decode after them is faster too
                set("LLAMA_MOE_STREAM_USED", "2048");
                cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, ub);
                cparams.n_batch  = cparams.n_ctx;
                LLAMA_LOG_INFO("%s: layer-major prompts (host-to-device link %.1f GB/s): batch %u, ubatch %u (LLAMA_LAYER_MAJOR=0: off)\n",
                    __func__, link, cparams.n_batch, cparams.n_ubatch);
            } else {
                LLAMA_LOG_INFO("%s: layer-major prompts: off (host-to-device link %.1f GB/s, on below %.1f)\n", __func__, link, link_max);
            }
        }
    }
    // zero-split decode by default (LLAMA_MOE_ZERO_SPLIT unset; 0: off, 1: also outside the rule below): Qwen4-35B-A3B, the MoE cache sized
    // automatically, one NVIDIA GPU (Volta or newer) that cannot hold the experts, RAM that holds them all. The decode graph runs without a CPU sync
    // per layer (the device looks up its slots, the CPU computes the misses, a swap tier follows the routing), the KV cache maps
    // its pages as it grows, and a prompt's evicted experts go back after it. Each switch only where the user did not set it.
    // Not for no-alloc contexts (the fit probe), as above
    static const char * zs_env = getenv("LLAMA_MOE_ZERO_SPLIT");
    static const int zs_user = zs_env ? atoi(zs_env) : -1;
    // Qwen4-35B-A3B only, not the larger Qwen3.8 (same architecture): its misses go to the CPU in larger numbers, 2026-12-29, IQ3_S with 4 drafts:
    // 5070 Ti 80.5 -> 48.7 tok/s, 5090 198 -> 159
    const bool zs_model = model.arch == LLM_ARCH_QWEN4EXP && ((model.hparams.n_expert == 256 && model.hparams.n_embd == 2048) || zs_user > 0);
    if (zs_user != 0 && !model.no_alloc() && params.moe_cache_size == SIZE_MAX && zs_model && cparams.causal_attn &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        static const std::vector<std::pair<const char *, const char *>> zs_set = [] {
            std::vector<std::pair<const char *, const char *>> v;
            for (const auto & kv : std::initializer_list<std::pair<const char *, const char *>> {
                    { "LLAMA_MOE_DOORBELL", "1" }, { "LLAMA_MOE_DB_FLEX", "1" }, { "LLAMA_MOE_DB_DEVPLAN", "1" }, { "LLAMA_MOE_DB_SWAP", "96" },
                    { "LLAMA_MOE_DB_SWAP_RATIO", "2" }, { "LLAMA_MOE_DB_SWAP_MIN", "2" }, { "LLAMA_KV_ONDEMAND", "1" }, { "LLAMA_MOE_LEND_REFILL", "64" } }) {
                if (getenv(kv.first) == nullptr) {
                    v.push_back(kv);
                }
            }
            return v;
        }();
        size_t host = 0;
        for (const auto & ly : model.layers) {
            for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
                if (t && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                    host += ggml_nbytes(t);
                }
            }
        }
        std::vector<ggml_backend_dev_t> gpus_z;
        for (const auto & d : model.devices) {
            if (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus_z.push_back(d.dev);
            }
        }
        size_t free = 0, total = 0;
        bool nvidia = false;
        if (gpus_z.size() == 1) {
            ggml_backend_dev_memory(gpus_z[0], &free, &total);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpus_z[0]);
            // Volta and newer: a GTX 1070 (Pascal) gains 2% with a draft and loses 3-4% without one (2026-12-24); a 7900 XTX loses 6%
            auto fcc = (int (*)(ggml_backend_buffer_type_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_buft_cc");
            nvidia = strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && fcc && fcc(ggml_backend_dev_buffer_type(gpus_z[0])) >= 700;
        }
        const size_t ram    = llama_moe_ram_limit();
        const size_t margin = ((size_t) 2 << 30) + ram/16;
        // the KV cache, the compute buffers and the margin take ~2.7 GiB of the free VRAM: 24 GB cards hold 18-19 of Qwen4 UD-Q4_K_XL's 19.9 GiB. 3090 Ti,
        // 2026-12-28, 20.7 GiB free: ms per round with drafts conversation -7%, code -2%, JSON -1%, prose 0; without drafts +2%
        const size_t used = (size_t) 3 << 30;
        const bool fire = gpus_z.size() == 1 && host > 0 && (zs_user > 0 || (nvidia && host + used > free && host + margin <= ram && !llama_moe_mapped_tight(model, host)));
        // refreshed for each context: a later one that does not meet the rule gets the plain path back
        for (const auto & kv : zs_set) {
#if defined(_WIN32)
            _putenv_s(kv.first, fire ? kv.second : "");
#else
            if (fire) {
                setenv(kv.first, kv.second, 1);
            } else {
                unsetenv(kv.first);
            }
#endif
        }
        LLAMA_LOG_INFO("%s: zero-split decode: %s (%.1f GiB of host experts, %.1f GiB free VRAM, %.1f GiB of RAM%s) (LLAMA_MOE_ZERO_SPLIT=0/1: off / on)\n",
            __func__, fire ? "on" : "off", host/1073741824.0, free/1073741824.0, ram/1073741824.0, nvidia ? "" : ", not one NVIDIA GPU, Volta or newer");
    }
    // automatic prompt ubatch (LLAMA_MOE_UBATCH unset, set by the argument parser): 8192 when one GPU holds the MoE cache, the
    // model's layers carry over 2 GiB of host experts (a prompt is PCIe-bound: half as many passes over them) and two copies of a
    // layer fit easily (the layer streaming's staging). Decided here, before anything is sized by the ubatch (pcbox1 5090 +
    // 128 GB, Maya-XS DeepSeek-V4.1, 15.7k tokens: 11.5 -> 8.4 s). Also with smaller layers when the GPU has >= 20 GiB free, so
    // the larger lend (Qwen3.8 on the 5090: 7.2 of 24 GB) leaves most of the cache: Qwen3.8 1.0 GiB layers, 2026-12-03, prompt
    // eval 6k 2125 -> 1786 ms, 16k 4174 -> 3912, decode after them ~1% slower (it was copy-bound at 4096: 120 GB per 16k prompt)
    if (getenv("LLAMA_MOE_UBATCH_AUTO") && params.moe_cache_size == SIZE_MAX && cparams.n_ubatch == 4096 && cparams.n_batch >= 8192) {
        size_t biggest = 0;
        for (const auto & ly : model.layers) {
            size_t lb = 0;
            for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
                if (t && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                    lb += ggml_nbytes(t);
                }
            }
            biggest = std::max(biggest, lb);
        }
        std::vector<ggml_backend_dev_t> gpus_u;
        for (const auto & d : model.devices) {
            if (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus_u.push_back(d.dev);
            }
        }
        size_t free = 0, total = 0;
        if (gpus_u.size() == 1) {
            ggml_backend_dev_memory(gpus_u[0], &free, &total);
        }
        if (gpus_u.size() == 1 && biggest > 0 && (biggest >= ((size_t) 2 << 30) || free >= ((size_t) 20 << 30)) &&
                2*biggest + ((size_t) 2 << 30) < free/2) {
            cparams.n_ubatch = 8192;
            LLAMA_LOG_INFO("%s: MoE layers of %zu MiB of host experts: prompt ubatch 8192 (LLAMA_MOE_UBATCH to set it)\n", __func__, biggest >> 20);
        }
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size   = params.moe_cache_size;
    cparams.moe_cache_margin = params.moe_cache_margin;
    cparams.moe_cache_margin_draft = std::min(params.moe_cache_margin_draft, params.moe_cache_margin);
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    if (cparams.moe_cache_cpu_share > 0.0f) {
        // tandem.cpp's MoE cache decides per layer and batch which missed experts run on the CPU (see llama_moe_cache)
        LLAMA_LOG_WARN("%s: moe_cache_cpu_share = %.2f is an upstream MoE cache option, ignored by tandem.cpp's MoE cache\n",
            __func__, cparams.moe_cache_cpu_share);
    }

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified && model.arch != LLM_ARCH_NEMOCHONK;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0 && model.split_mode() != LLAMA_SPLIT_MODE_NONE && model.split_mode() != LLAMA_SPLIT_MODE_LAYER) {
            throw std::runtime_error("the MoE cache (--moe-cache-mib) supports --split-mode none and layer only");
        }
        // default 4 ranges on CUDA; LLAMA_MOE_CHUNKS=<n> also on ROCm (not yet validated there), 0 or 1 = whole tensors
        const char * chunks_env = getenv("LLAMA_MOE_CHUNKS");
        const int    n_chunks   = chunks_env ? atoi(chunks_env) : 4;
        // Ranges need a copy callback per visit to remap the selected expert ids.
        if (n_chunks > 1 && cparams.op_offload && !cparams.pipeline_parallel) {
            // before the compute buffers are reserved: the ranges shrink the weight copies of the large-batch graphs
            moe_chunks = std::make_unique<llama_moe_chunks>(model, backend_ptrs, std::min(n_chunks, 64), chunks_env != nullptr);
        }
        // layer streaming for prompt batches (LLAMA_MOE_STREAM=0: off): one GPU, ubatch above 1024 (at that size every expert
        // of a layer is used), slot lending possible, and two copies of the largest layer's experts well inside the free VRAM
        // (DeepSeek-V4.1 IQ2_XS: 3.2 GiB per layer, too much for a 16 GB card: the ranges with overlapped copies there)
        // LLAMA_MOE_STREAM_MIN=T (test switch, default 1024): stream prompt batches of more than T tokens (Qwen4: 8 of 256 experts
        // per token, a 512-token batch already uses nearly every expert of a layer)
        // read per context: the fit probe's context comes before the prompt defaults set it (a static kept 1024 there: 1024-token
        // ubatches were never streamed, 16k prompt 3x slower)
        const int64_t stream_min = getenv("LLAMA_MOE_STREAM_MIN") ? std::max(64, atoi(getenv("LLAMA_MOE_STREAM_MIN"))) : 1024;
        // Streaming indexes tensors in increasing layer order. A loop revisits the same tensors.
        if (model.arch != LLM_ARCH_INKLING2_LOOP && cparams.moe_cache_size == SIZE_MAX && moe_chunks && cparams.n_ubatch > stream_min && !model.no_alloc() &&
                (!getenv("LLAMA_MOE_STREAM") || atoi(getenv("LLAMA_MOE_STREAM")) != 0)) {
            std::vector<ggml_backend_dev_t> gpus_s;
            ggml_backend_buffer_type_t buft_s = nullptr;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    gpus_s.push_back(dev);
                    buft_s = backend_buft[i];
                }
            }
            if (gpus_s.size() == 1 && llama_moe_cache::flex_ok(buft_s)) {
                size_t biggest = 0;
                std::vector<stream_layer> sl;
                for (const auto & ly : model.layers) {
                    stream_layer L;
                    size_t off = 0;
                    bool host = true;
                    for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
                        if (t == nullptr) {
                            continue;
                        }
                        host = host && t->buffer && ggml_backend_buffer_is_host(t->buffer) && t->ne[2] > 1;
                        L.tensors.push_back({ t, off });
                        off = GGML_PAD(off + ggml_backend_buft_get_alloc_size(buft_s, t) + 4096, 4096);
                    }
                    if (host && !L.tensors.empty()) {
                        biggest = std::max(biggest, off);
                        sl.push_back(L);
                    }
                }
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(gpus_s[0], &free, &total);
                // LLAMA_MOE_STREAM=2: on even when two layers do not fit this rule (layer-major prompts: the staging comes out of the
                // lent cache, and a smaller ubatch shrinks the compute buffers without costing reads)
                const bool force = getenv("LLAMA_MOE_STREAM") && atoi(getenv("LLAMA_MOE_STREAM")) == 2;
                if (!sl.empty() && (force || 2*biggest + ((size_t) 2 << 30) < free/2)) {
                    stream_layers = std::move(sl);
                    for (int32_t li = 0; li < (int32_t) stream_layers.size(); ++li) {
                        for (const auto & [t, o] : stream_layers[li].tensors) {
                            stream_map[t] = { li, o };
                        }
                    }
                    stream_bytes = biggest;
                    moe_chunks->max_tokens = stream_min;

                    LLAMA_LOG_INFO("%s: MoE layer streaming for prompt batches of more than %d tokens: %zu layers, 2 staging buffers of %zu MiB\n",
                        __func__, (int) stream_min, stream_layers.size(), stream_bytes >> 20);
                } else if (!sl.empty()) {
                    LLAMA_LOG_INFO("%s: MoE layer streaming: 2 x %zu MiB does not fit beside the cache (%zu MiB free), off\n",
                        __func__, biggest >> 20, free >> 20);
                }
            }
        }
        // LLAMA_MTP_STREAM_ONCE=1 + LLAMA_MTP_UBATCH_LENT=N > the stream threshold (test switches): the MTP draft context (small
        // ubatch, so no streaming above) streams its layer in its pass over a prompt (N-token ubatches in the target's lent VRAM):
        // one staging buffer, uploaded once per call (stream_keep_guard in decode), freed before the call returns
        {
            const char * so = getenv("LLAMA_MTP_STREAM_ONCE");
            const char * ul = getenv("LLAMA_MTP_UBATCH_LENT");
            // its own threshold, the small ubatch: every larger ubatch of the pass reads the one staged copy. With the target's threshold (1024 where
            // prompts run layer-major) the 1024-token ubatches missed it and copied the whole layer each: a 16k prompt took 0.3 s longer on
            // PCIe 4.0 x16, 1 s on x4 (8 GB card, 2026-12-26)
            const int64_t mtp_min = std::min<int64_t>(stream_min, std::max<int64_t>(64, cparams.n_ubatch));
            if (so && atoi(so) != 0 && ul && atoi(ul) > mtp_min && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    stream_bytes == 0 && moe_chunks && !model.no_alloc()) {
                ggml_backend_dev_t gdev = nullptr;
                ggml_backend_buffer_type_t buft_s = nullptr;
                int n_g = 0;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        gdev = dev; buft_s = backend_buft[i]; n_g++;
                    }
                }
                ggml_backend_reg_t greg = gdev ? ggml_backend_dev_backend_reg(gdev) : nullptr;
                auto cp = greg ? (void (*)(ggml_backend_t, void *, const void *, size_t))
                    ggml_backend_reg_get_proc_address(greg, "ggml_backend_cuda_copy_ptr_async") : nullptr;
                size_t biggest = 0;
                std::vector<stream_layer> sl;
                if (n_g == 1 && cp) {
                    // only the layers this context runs (a grafted head: the target's layers are in the same model)
                    const size_t il0 = model.hparams.n_layer_nextn > 0 && model.hparams.n_layer_nextn < model.layers.size() ?
                        model.layers.size() - model.hparams.n_layer_nextn : 0;
                    for (size_t il = il0; il < model.layers.size(); ++il) {
                        const auto & ly = model.layers[il];
                        stream_layer L;
                        size_t off = 0;
                        bool host = true;
                        for (const ggml_tensor * t : { ly.ffn_gate_up_exps, ly.ffn_gate_exps, ly.ffn_up_exps, ly.ffn_down_exps }) {
                            if (t == nullptr) {
                                continue;
                            }
                            host = host && t->buffer && ggml_backend_buffer_is_host(t->buffer) && t->ne[2] > 1;
                            L.tensors.push_back({ t, off });
                            off = GGML_PAD(off + ggml_backend_buft_get_alloc_size(buft_s, t) + 4096, 4096);
                        }
                        if (host && !L.tensors.empty()) {
                            biggest = std::max(biggest, off);
                            sl.push_back(L);
                        }
                    }
                }
                auto & st = copy_experts;
                st.ovl_be = !sl.empty() ? ggml_backend_dev_init(gdev, nullptr) : nullptr;
                st.ovl_rec[0] = st.ovl_be ? ggml_backend_event_new(gdev) : nullptr;
                st.ovl_up[0]  = st.ovl_be ? ggml_backend_event_new(gdev) : nullptr;
                if (st.ovl_rec[0] && st.ovl_up[0]) {
                    stream_layers = std::move(sl);
                    for (int32_t li = 0; li < (int32_t) stream_layers.size(); ++li) {
                        for (const auto & [t, o] : stream_layers[li].tensors) {
                            stream_map[t] = { li, o };
                        }
                    }
                    stream_bytes = biggest;
                    moe_chunks->max_tokens = mtp_min;
                    st.n_sbuf = 1;
                    st.copy_ptr = cp;
                    st.copy_batch = (void (*)(ggml_backend_t, size_t, void * const *, const void * const *, const size_t *))
                        ggml_backend_reg_get_proc_address(greg, "ggml_backend_cuda_copy_batch_async");
                    LLAMA_LOG_INFO("%s: MTP draft: its layer streamed in prompt passes of more than %d tokens (LLAMA_MTP_STREAM_ONCE): "
                        "one staging buffer of %zu MiB while the target's slots are lent, uploaded once per pass\n",
                        __func__, (int) mtp_min, stream_bytes >> 20);
                } else {
                    LLAMA_LOG_WARN("%s: LLAMA_MTP_STREAM_ONCE: no host expert layer, copy function, stream or events: off\n", __func__);
                }
            }
        }
        size_t flex_req = 0, flex_extra = 0;   // flex_extra: the staging buffers, lent only when the experts are resident
        size_t flex_need = 0;                  // the least lending that works: the compute buffers' growth + 512 MiB
        size_t prompt_reserve = 0;              // kept free for prompt temporaries where slot lending is not possible (below)
        if (cparams.moe_cache_size == SIZE_MAX) {
            // auto: the compute buffers of the worst-case graphs first (without the cache: its graph differs only by views and
            // the hybrid's small host tensors), then what is left of the devices' memory, minus the margin
            // with several GPUs each keeps the margin without the draft's part, and the last one (where a layer-split draft model
            // loads: its layer and output) also the draft's part; the cache is then split by what each GPU has left
            sched_reserve();
            // slot lending (one GPU with VMM, ubatch above 512, LLAMA_MOE_FLEX=0: off): the compute buffers of 512-token ubatches
            // are reserved, and the difference to the full ubatch's is cache slots that prompt batches borrow (pcbox 5070 Ti
            // 16 GB: -ub 4096 took 1.3 GB of Qwen3.8's cache, 2.1 GB of DS4.1's, decode -7% / -9%)
            {
                size_t n_gpu = 0, big = 0;
                ggml_backend_buffer_type_t gpu_buft = nullptr;
                for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        n_gpu++;
                        big += backend_buf_exp_size[i];
                        gpu_buft = backend_buft[i];
                    }
                }
                // with a lowered streaming threshold the lending's small ubatch follows it (batches of at most stream_min tokens
                // are not streamed), and the staging buffers are lent even where the compute buffers hardly grow
                const uint32_t small_ub = stream_bytes > 0 ? (uint32_t) std::min<int64_t>(512, stream_min) : 512;
                if (n_gpu == 1 && cparams.n_ubatch > small_ub && llama_moe_cache::flex_ok(gpu_buft) && !model.no_alloc()) {
                    reserve_ub = small_ub;
                    sched_need_reserve = true;
                    sched_reserve();
                    size_t small = 0;
                    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            small += backend_buf_exp_size[i];
                        }
                    }
                    // over the difference: the large graphs' allocator does not always pack as tightly as at reserve time, and the
                    // backend's memory pool grows with the batch's temporaries (quantized activations, attention scratch), which the
                    // reserve does not count: half the difference, at least 512 MiB (Qwen3.8 at ubatch 8192 ran out of memory on a
                    // 16k prompt with 64 MiB). Lent only while a prompt runs, so the margin costs decode nothing
                    // LLAMA_MOE_LEND_SLACK_MIB=N (test switch): that minimum; the temporaries follow the ubatch, small cards need less
                    const size_t slack = (size_t) (getenv("LLAMA_MOE_LEND_SLACK_MIB") ? std::max(0, atoi(getenv("LLAMA_MOE_LEND_SLACK_MIB"))) : 512) << 20;
                    flex_req = big > small + ((size_t) 256 << 20) || (stream_bytes > 0 && stream_min < 1024 && big >= small) ?
                        big - small + std::max<size_t>((big - small)/2, slack) : 0;
                    flex_need = flex_req > 0 ? big - small + slack : 0;
                    // LLAMA_MOE_OVERLAP (default on): two staging buffers of the largest expert range for the overlapped prompt
                    // copies, lent with the rest; a second backend (stream) and four events on the GPU
                    const char * ov = getenv("LLAMA_MOE_OVERLAP");
                    if (flex_req > 0 && moe_chunks && (stream_bytes > 0 || !ov || atoi(ov) != 0)) {
                        const int nc = std::min(n_chunks, 64);
                        size_t biggest = 0;
                        for (const auto & ly : model.layers) {
                            for (const ggml_tensor * t : { ly.ffn_up_exps, ly.ffn_gate_exps, ly.ffn_down_exps, ly.ffn_gate_up_exps }) {
                                if (t && t->ne[2] > 1) {
                                    biggest = std::max(biggest, (size_t) ((t->ne[2] + nc - 1)/nc)*t->nb[2]);
                                }
                            }
                        }
                        ggml_backend_dev_t gdev = ggml_backend_buft_get_device(gpu_buft);
                        ggml_backend_reg_t greg = gdev ? ggml_backend_dev_backend_reg(gdev) : nullptr;
                        auto cp = greg ? (void (*)(ggml_backend_t, void *, const void *, size_t))
                            ggml_backend_reg_get_proc_address(greg, "ggml_backend_cuda_copy_ptr_async") : nullptr;
                        auto & st = copy_experts;
                        st.ovl_be = cp && biggest > 0 ? ggml_backend_dev_init(gdev, nullptr) : nullptr;
                        bool ok = st.ovl_be != nullptr;
                        // LLAMA_MOE_STREAM_BUFS=N (2..4, default 2): layer streaming's staging buffers; with N the copy stream
                        // runs up to N - 1 layers ahead of the compute (2: one layer, the upload of L + 1 overlaps layer L only)
                        const char * sb = getenv("LLAMA_MOE_STREAM_BUFS");
                        // 1 (layer-major prompts on small cards): one buffer, each layer's upload waits for the previous layer's
                        // compute (every ubatch of it), the experts are uploaded once per prompt anyway
                        st.n_sbuf = stream_bytes > 0 && sb ? std::max(1, std::min(4, atoi(sb))) : 2;
                        for (int i = 0; i < std::max(2, st.n_sbuf) && ok; ++i) {   // stream_copy_used takes two in any case
                            st.ovl_rec[i] = ggml_backend_event_new(gdev);
                            st.ovl_up[i]  = ggml_backend_event_new(gdev);
                            ok = st.ovl_rec[i] && st.ovl_up[i];
                        }
                        if (ok && stream_bytes > 0) {
                            st.copy_ptr = cp;
                            st.copy_batch = (void (*)(ggml_backend_t, size_t, void * const *, const void * const *, const size_t *))
                                ggml_backend_reg_get_proc_address(greg, "ggml_backend_cuda_copy_batch_async");
                            flex_extra = (size_t) st.n_sbuf*stream_bytes;
                            LLAMA_LOG_INFO("%s: MoE layer streaming: its %d x %zu MiB lent with the rest\n", __func__, st.n_sbuf, stream_bytes >> 20);
                            // layer-major carries in VRAM (LLAMA_LM_CARRY_VRAM_MIB): their budget is lent too (the cache caps it)
                            const char * lme = getenv("LLAMA_LAYER_MAJOR");
                            if (lme && atoi(lme) > 0 && llama_lm_carry_vram_mib() > 0) {
                                // optional: the cache adds it in lend_select as far as its slots allow (not part of the minimum)
                                LLAMA_LOG_INFO("%s: layer-major carries: up to %zu MiB lent where the cache allows, stored as %s\n", __func__,
                                    llama_lm_carry_vram_mib(), llama_lm_carry_f16() ? (getenv("LLAMA_LM_CARRY_F16") ?
                                    "F16 (LLAMA_LM_CARRY_F16=1)" : "F16 (they come out of the expert cache: half the VRAM, rounded once per layer; LLAMA_LM_CARRY_F16=0 keeps F32)")
                                    : "F32");
                            }
                        } else if (ok) {
                            st.copy_ptr = cp;
                            ovl_staging = GGML_PAD(biggest + ((size_t) 1 << 20), (size_t) 1 << 20);
                            flex_extra = 2*ovl_staging;
                            LLAMA_LOG_INFO("%s: MoE prompt copies overlapped with the compute: 2 staging buffers of %zu MiB, lent with the rest\n",
                                __func__, ovl_staging >> 20);
                        } else {
                            LLAMA_LOG_WARN("%s: MoE prompt copy overlap: no second stream or events on this device, off\n", __func__);
                        }
                    }
                    if (flex_req == 0) {
                        reserve_ub = 0;
                        sched_need_reserve = true;
                        sched_reserve();
                    } else {
                        flex_ub = small_ub;
                        flex_growth = big - small;
                        LLAMA_LOG_INFO("%s: MoE cache slot lending: compute buffers %zu MiB at ubatch %u, %zu MiB at %u: %zu MiB of the cache lent to prompt batches\n",
                            __func__, big >> 20, cparams.n_ubatch, small >> 20, small_ub, flex_req >> 20);
                    }
                } else if (n_gpu == 1 && cparams.n_ubatch > small_ub && !model.no_alloc()) {
                    // no slot lending (no VMM: ROCm's default build): the full ubatch's compute buffers stay reserved, but the batch's
                    // temporaries (the backend's memory pool) and, on ROCm, the runtime's own memory on the first long prompt (kernel
                    // scratch, library workspaces) are not counted, and the auto cache left too little: Qwen4-35B, RX 7900 XTX 24 GB,
                    // 16k prompt ran out of memory with 1.3 GB free (needs ~1.4 GB, 2026-12-15). Kept free as the lending's
                    // headroom: half the difference to 512-token ubatches, at least 512 MiB, + 256 MiB for the runtime.
                    // LLAMA_MOE_PROMPT_RESERVE_MIB sets it
                    reserve_ub = small_ub;
                    sched_need_reserve = true;
                    sched_reserve();
                    size_t small = 0;
                    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            small += backend_buf_exp_size[i];
                        }
                    }
                    reserve_ub = 0;
                    sched_need_reserve = true;
                    sched_reserve();
                    const char * pr = getenv("LLAMA_MOE_PROMPT_RESERVE_MIB");
                    prompt_reserve = pr ? (size_t) std::max(0, atoi(pr)) << 20 :
                        std::max<size_t>(big > small ? (big - small)/2 : 0, (size_t) 512 << 20) + ((size_t) 256 << 20);
                    LLAMA_LOG_INFO("%s: MoE cache auto size: no slot lending on this device: compute buffers %zu MiB at ubatch %u, %zu MiB at %u: "
                        "%zu MiB kept free for prompt temporaries (LLAMA_MOE_PROMPT_RESERVE_MIB)\n",
                        __func__, big >> 20, cparams.n_ubatch, small >> 20, small_ub, prompt_reserve >> 20);
                }
            }
            // LLAMA_GRAPH_POOL: each pooled scheduler has its own compute buffers for small batches (up to 8 tokens), and with a
            // long context these grow with the KV cache (~110 MiB each at 45k tokens on a 12 GB card ran it out of memory,
            // issue #2): measured here for the full context on a scratch scheduler and kept free per device on top of the margin.
            // The pool gains ~1%, so it gets at most LLAMA_GRAPH_POOL_MIB (default 256) per device: fewer entries, or none, at long
            // contexts (DeepSeek-V4.1 at 48k: 395 MiB per entry)
            std::map<ggml_backend_dev_t, size_t> pool_bytes;
            {
                const char * pe = getenv("LLAMA_GRAPH_POOL");
                const int    k  = pe ? atoi(pe) : 0;
                const char * pm = getenv("LLAMA_GRAPH_POOL_MIB"); // < 0: not counted (the 2026-11-11 release behaviour)
                if (k > 0 && !(pm && atoi(pm) < 0) && memory && !cparams.training && !model.no_alloc()) {
                    auto mctx = memory->init_full();
                    // as the tg reserve: one ubatch over every sequence (a KV stream each), here of up to 8 tokens per sequence; the
                    // buffers hardly depend on the token count (Qwen3.8 at 48k: 745 / 750 / 757 MiB for 1 / 4 / 8 tokens)
                    const uint32_t ns = cparams.n_seq_max;
                    const uint32_t nt = std::max(ns, std::min<uint32_t>(8, std::min(cparams.n_ctx, cparams.n_ubatch))/ns*ns);
                    std::vector<size_t> sizes(backend_ptrs.size(), 0);
                    ggml_backend_sched_ptr tmp(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                        gf_res_reserve->get_max_nodes(), cparams.pipeline_parallel, cparams.op_offload));
                    const uint32_t save_inputs = n_input_tensors;
                    std::swap(sched, tmp);
                    const bool ok = mctx && graph_reserve(nt, ns, nt, mctx.get(), true, sizes.data()) != nullptr;
                    std::swap(sched, tmp);
                    n_input_tensors = save_inputs;
                    std::map<ggml_backend_dev_t, size_t> one; // per entry
                    for (size_t i = 0; ok && i < backend_ptrs.size(); ++i) {
                        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
                        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            one[dev] += sizes[i];
                        }
                    }
                    const size_t budget = (size_t) (pm ? std::max(0, atoi(pm)) : 256)*1024*1024;
                    int    k_fit = ok ? k : 0;
                    size_t per   = 0;
                    for (const auto & [dev, sz] : one) {
                        per = std::max(per, sz);
                        if (sz > 0) {
                            k_fit = std::min<int>(k_fit, (int) (budget/sz));
                        }
                    }
                    for (const auto & [dev, sz] : one) {
                        pool_bytes[dev] = (size_t) k_fit*sz;
                    }
                    graph_pool_k = k_fit;
                    graph_pool.clear();
                    graph_pool_reset();
                    LLAMA_LOG_INFO("%s: MoE cache auto size: %d of %d pooled graphs (LLAMA_GRAPH_POOL, %.0f MiB each at the full context, "
                        "LLAMA_GRAPH_POOL_MIB %zu) keep %zu MiB for their compute buffers\n",
                        __func__, k_fit, k, per/1024.0/1024.0, budget/(1024*1024), (size_t) k_fit*per/(1024*1024));
                }
            }
            std::vector<ggml_backend_dev_t> gpus;
            for (const auto & d : model.devices) {
                if (!d.is_meta && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    gpus.push_back(d.dev);
                }
            }
            // LLAMA_HC_BASALT (hc-basalt.cu test port): its 8-bit copies of the hyper-connection matrices (96 x ~6.6 MB =
            // ~630 MiB for Qwen3.8) and its scratch are allocated at the first evaluation, after the cache took the free memory
            // (512 MiB ran out with MTP: alloc failure in decode, 2026-12-04)
            static const bool hc_basalt = getenv("LLAMA_HC_BASALT") != nullptr && atoi(getenv("LLAMA_HC_BASALT")) != 0;
            const size_t margin = cparams.moe_cache_margin + (hc_basalt ? ((size_t) 896 << 20) : 0) + prompt_reserve;
            size_t free_sum = 0;
            size_t avail_sum = 0;
            for (size_t i = 0; i < gpus.size(); ++i) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(gpus[i], &free, &total);
                const size_t reserve = (i + 1 == gpus.size() ? margin : margin - cparams.moe_cache_margin_draft) +
                    (pool_bytes.count(gpus[i]) ? pool_bytes[gpus[i]] : 0);
                free_sum  += free;
                avail_sum += free > reserve ? free - reserve : 0;
                moe_cache_dev_budget[gpus[i]] = free > reserve ? free - reserve : 0;
            }
            if (gpus.size() < 2) {
                moe_cache_dev_budget.clear();
            }
            cparams.moe_cache_size = avail_sum/(1024*1024)*(1024*1024);
            LLAMA_LOG_INFO("%s: MoE cache auto size: %zu MiB (%zu MiB free after the compute buffers, %zu MiB margin)\n", __func__,
                cparams.moe_cache_size/(1024*1024), free_sum/(1024*1024), margin/(1024*1024));
            if (cparams.moe_cache_size < (size_t) 256*1024*1024) {
                LLAMA_LOG_WARN("%s: MoE cache auto size: less than 256 MiB free, the cache is disabled\n", __func__);
                cparams.moe_cache_size = 0;
            }
        }
        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size,
                moe_cache_dev_budget, flex_req, flex_extra, flex_need);
            mc = moe_cache.get();
            // LLAMA_KV_ONDEMAND: the KV caches (this context's and a draft context's) take their new pages from this cache
            if (getenv("LLAMA_KV_ONDEMAND") && atoi(getenv("LLAMA_KV_ONDEMAND")) != 0) {
                llama_moe_cache * mcp = mc;
                llama_kv_vram_give() = [mcp](size_t bytes) { return mcp->vram_give(bytes); };
                llama_kv_vram_take() = [mcp](size_t bytes) { return mcp->vram_take(bytes); };
            }
            if (flex_ub > 0 && moe_cache->flex_size() == 0) {
                // slot lending was sized in but did not happen (too few slots: a long -c leaves a small cache): the full ubatch's
                // compute buffers would find no room and the first long prompt fails (issue #11). Prompts run in ubatches of
                // flex_ub tokens instead, whose buffers are the ones reserved now
                LLAMA_LOG_WARN("%s: MoE cache slot lending off: prompts in ubatches of %u tokens (was %u); a smaller -c or -ub "
                    "leaves room for larger ones\n", __func__, flex_ub, cparams.n_ubatch);
                cparams.n_ubatch = flex_ub;
                flex_ub = 0;
                reserve_ub = 0;
            }
            if (!cparams.op_offload) {
                moe_cache->disable_prefill_share();
            }
            if (stream_bytes > 0 && !moe_cache->experts_resident() && moe_cache->stream_reads_ok()) {
                // store mode, arena short of the experts: still streamed; the worker reads each layer's missing experts into the
                // arena one layer ahead (O_DIRECT, parallel), so the reads overlap the compute instead of stalling each layer
                copy_experts.s_read = true;
                ovl_staging = 0;
                LLAMA_LOG_INFO("%s: MoE layer streaming: experts not all in RAM, each layer's missing ones read from the SSD one layer ahead (LLAMA_MOE_STREAM_READ=0: off)\n", __func__);
            } else if (stream_bytes > 0 && !moe_cache->experts_resident() && moe_cache->stream_mapped_ok()) {
                // experts in a file mapping the RAM can hold (too little RAM to keep a pinned copy): copied into a pinned ring by a few threads
                copy_experts.s_map = true;
                ovl_staging = 0;
                LLAMA_LOG_INFO("%s: MoE layer streaming: from the file mapping through a pinned ring (LLAMA_MOE_STREAM_MAPPED=0: off)\n", __func__);
            } else if (stream_bytes > 0 && !moe_cache->experts_resident() && moe_cache->stream_file_ok()) {
                copy_experts.s_file = true;
                copy_experts.s_reader = std::make_unique<llama_mapped_reader>();
                ovl_staging = 0;
                LLAMA_LOG_INFO("%s: MoE layer streaming: read from the model file past the page cache through a pinned ring (LLAMA_MOE_STREAM_FILE=0: off)\n", __func__);
            } else if ((stream_bytes > 0 || ovl_staging > 0) && !moe_cache->experts_resident()) {
                // experts read from the SSD (a file mapping, or store mode without a complete fill): the copies fault and the
                // earlier path, with its synchronous read-ahead, is faster (pcbox1 128 GB, DeepSeek-V4.1 IQ2_XS mapped: 15.7k
                // tokens 203-209 s streamed vs 56-58 s; pcbox 64 GB store mode: overlap 215-221 s vs 178-208 s)
                LLAMA_LOG_INFO("%s: MoE prompt copy overlap / layer streaming: off (experts not all in pinned RAM)\n", __func__);
                stream_bytes = 0;
                ovl_staging  = 0;
                if (moe_chunks) {
                    moe_chunks->max_tokens = 0;
                }
            }
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    if (moe_cache) {
        llama_kv_vram_give() = nullptr;   // LLAMA_KV_ONDEMAND: the hook into this context's expert cache
        llama_kv_vram_take() = nullptr;
    }

    if (!graph_pool.empty()) {
        LLAMA_LOG_INFO("%s: graph pool (%zu): %zu swaps reused a pooled graph, %zu rebuilt in a pooled scheduler\n", __func__,
            graph_pool.size(), n_pool_hits, n_pool_misses);
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    // llama-moe: not across a change of reserve_ub (MoE cache slot lending): the reused buffers only grow, so the small
    // reserve after a prompt kept the prompt-sized buffers (rebase 2026-12-05: 3.3 GiB less cache, out of memory in W4)
    if (sched && params.can_reuse(sched_params_cur) && reserve_ub == sched_reserve_ub_cur) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_placed_copy_callback(sched.get(), sched_placed_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    sched_main = sched.get();

    sched_params_cur = params;
    sched_reserve_ub_cur = reserve_ub;
}

static void lc_od_dbg_free(const char * what, const llama_context * ctx, int ctx_type, uint32_t n_tokens) {
    static const bool on = getenv("LLAMA_KV_ONDEMAND_DEBUG") != nullptr;
    if (!on) return;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            LLAMA_LOG_INFO("od-dbg %-14s ctx %p type %d n_tokens %5u: %s free %zu MiB\n", what, (const void *) ctx, ctx_type, n_tokens,
                ggml_backend_dev_name(d), f >> 20);
        }
    }
}

// LLAMA_MOE_STREAM_USED, see stream_used_on
int64_t llama_context::stream_used_max() {
    const char * v = getenv("LLAMA_MOE_STREAM_USED");   // set by the constructor for Qwen4: not cached
    return v ? atoll(v) : 0;
}

void llama_context::moe_flex_step(uint32_t n_tokens) {
    if (!mc || flex_ub == 0) {
        return;
    }
    if (reserve_ub == 0 && lend_ub > 0 && n_tokens > lend_ub) {
        // the last prompt batch borrowed less than this one needs
        moe_prompt_done();
    }
    if ((n_tokens > flex_ub && reserve_ub > 0) || (n_tokens <= flex_ub && reserve_ub == 0)) {
        lc_od_dbg_free(n_tokens > flex_ub ? "flex release<" : "flex restore<", this, (int) cparams.ctx_type, n_tokens);
    }
    if (n_tokens > flex_ub && reserve_ub > 0) {
        // a prompt batch: the lent slots' VRAM goes to the full ubatch's compute buffers (reserved by the next sched_reserve)
        synchronize();
        // a prompt of one batch that stages the experts it uses borrows what a batch of its size needs: the full amount also
        // covers the largest ubatch and the layer-major carries, and evicts experts this prompt then uploads (16 GB card, 952
        // tokens: 4.1 GB lent, 1500 experts evicted)
        lend_ub = 0;
        size_t want = 0;
        if (moe_chunks && stream_base_tokens >= 0) {
            moe_chunks->used_now   = false;
            moe_chunks->max_tokens = stream_base_tokens;
        }
        if (n_tokens <= cparams.n_ubatch && stream_used_max() >= n_tokens && stream_bytes > 0 && copy_experts.n_sbuf <= 2) {
            lend_ub = std::min<uint32_t>(GGML_PAD(n_tokens, 256), cparams.n_ubatch);
            want = (size_t) ((double) flex_growth*(lend_ub - flex_ub)/std::max<uint32_t>(1, cparams.n_ubatch - flex_ub)) +
                2*stream_bytes + std::max<size_t>((size_t) 256 << 20, ((size_t) 512 << 20)*lend_ub/2048);
            if (mc->flex_lendable() < want) {
                lend_ub = 0;   // two staging buffers do not fit: as before
                want = 0;
            }
        }
        mc->flex_release(want);
        reserve_ub = 0;
        sched_need_reserve = true;
    } else if (n_tokens <= flex_ub && reserve_ub == 0) {
        // back to small batches: reserve the small compute buffers (frees the large ones), then the lent slots are mapped again
        synchronize();
        if (copy_experts.ovl_be) {
            if (copy_experts.s_thread.joinable()) {
                copy_experts.s_wait_all();
            }
            ggml_backend_synchronize(copy_experts.ovl_be);
            LLAMA_LOG_INFO("%s: MoE prompt copies: %zu expert ranges overlapped with the compute so far; host %.0f ms in the callback (ids %.0f, issuing copies %.0f); %zu layers streamed (%.1f GB)\n",
                __func__, copy_experts.n_ovl, copy_experts.ovl_t_cb/1000.0, copy_experts.ovl_t_ids/1000.0, copy_experts.ovl_t_copy/1000.0,
                copy_experts.n_stream, copy_experts.stream_bytes/1e9);
            if (copy_experts.u_n_layers > 0) {
                const auto & st = copy_experts;
                LLAMA_LOG_INFO("%s: MoE prompt layers with only the used experts staged: %zu; host experts used %zu, of these copied ahead %zu (%zu copied ahead in all), after the routing %zu, still on the way at the routing in %zu layers; "
                    "host per layer: %.0f us waiting for the routing, %.0f us planning and issuing\n", __func__, st.u_n_layers, st.u_n_used, st.u_n_ahead_hit, st.u_n_ahead, st.u_n_late, st.u_n_busy,
                    st.u_t_sync/st.u_n_layers, st.u_t_plan/st.u_n_layers);
            }
            if (copy_experts.s_read) {
                LLAMA_LOG_INFO("%s: MoE layer streaming: %.0f ms reading missing experts from the SSD (worker, one layer ahead); %.2f GB the arena could not place, through the bounce ring in %.0f ms\n",
                    __func__, copy_experts.s_read_us/1000.0, copy_experts.bnc_bytes/1e9, copy_experts.bnc_us/1000.0);
            }
        }
        copy_experts.ovl_free();
        reserve_ub = flex_ub;
        sched_need_reserve = true;
    }
}

void llama_context::moe_flex_back(uint32_t n_tokens) {
    if (mc && flex_ub > 0 && reserve_ub > 0 && !mc->flex_in()) {
        // the small compute buffers are back (their reserve freed the large ones): the lent slots too
        LC_PROF("ctx.decode.flex_restore");
        mc->flex_restore();
        lc_od_dbg_free("flex restored", this, (int) cparams.ctx_type, n_tokens);
    }
}

void llama_context::moe_prompt_done() {
    if (!mc || flex_ub == 0 || reserve_ub > 0) {
        return;
    }
    moe_flex_step(1);
    sched_reserve();
    moe_flex_back(1);
}

bool llama_context::set_rs_tail(uint32_t n) {
    if (!memory) {
        return false;
    }
    if (n > 0) {
        // ggml_gated_delta_net_set_tail is in the CPU, CUDA and HIP backends
        for (const auto & be : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be.get());
            if (dev == nullptr) {
                return false;
            }
            const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && strcmp(name, "CUDA") != 0 && strcmp(name, "ROCm") != 0) {
                return false;
            }
        }
    }
    return memory->set_rs_tail(n);
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    // the worst-case reserve belongs to the main scheduler: a reserve at run time (a memory update, a restored checkpoint)
    // used to land on whichever pooled scheduler was current, giving each pooled pair a prefill-sized buffer over time
    // (Qwen3.8 on the 5090: 6 x 249 MiB that the MoE cache margin counted as 6 x 18; out of memory on a W4 follow-up turn)
    graph_pool_main();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, reserve_ub > 0 ? std::min(reserve_ub, cparams.n_ubatch) : lend_ub > 0 ? std::min(lend_ub, cparams.n_ubatch) : cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }
    graph_pool_reset();

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // llama-moe: LLAMA_RESERVE_FAST=1: a reserve after the first (the switches between the small and the prompt-sized compute
    // buffers around each long prompt, slot lending) builds one prompt-sized graph instead of pp + tg + pp (pp >= tg here);
    // =2: no graph at all, the first graph that runs sizes the buffers (ggml-alloc reallocates on demand). The three builds of
    // a 8192-token Qwen3.8 graph took ~135 ms per prompt on pcbox1
    static const int reserve_fast = getenv("LLAMA_RESERVE_FAST") ? atoi(getenv("LLAMA_RESERVE_FAST")) : 0;
    // a lend for one prompt batch (moe_flex_step): that batch's graph sizes the buffers, nothing else runs in them
    if ((reserve_fast >= 2 || (reserve_ub == 0 && lend_ub > 0)) && sched_reserved_once && !model.no_alloc()) {
        LLAMA_LOG_INFO("%s: reserve skipped, took %.2f ms\n", __func__, (ggml_time_us() - t_start_us)/1000.0);
        return;
    }
    if (reserve_fast >= 1 && sched_reserved_once && !model.no_alloc()) {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
        LLAMA_LOG_INFO("%s: reserve (one graph, LLAMA_RESERVE_FAST=1) took %.2f ms\n", __func__, (ggml_time_us() - t_start_us)/1000.0);
        return;
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

bool llama_context::mtp_chain_enabled() const {
    return model.mtp_chain_tok != nullptr;
}

void llama_context::mtp_pass_ub_restore(uint32_t ub_small) {
    synchronize();
    cparams.n_ubatch = ub_small;
    // reserved at decode size (draft steps are a few tokens): a reserve at the small ubatch is sized for the KV cells now
    // in use (330 MiB at 256 tokens after a 32k prompt, vs 91 MiB at start) and kept that much past the lend's restore
    const uint32_t keep_ub = reserve_ub;
    reserve_ub = 8;
    sched_need_reserve = true;
    sched_reserve();
    reserve_ub = keep_ub;
    lc_od_dbg_free("mtp ub small", this, (int) cparams.ctx_type, ub_small);
}

void llama_context::mtp_pass_stream_free() {
    copy_experts.s_keep = false;
    copy_experts.s_cur = copy_experts.s_have = -1;
    // the staging buffer lives in the target's lent VRAM: freed before the target's next small batch restores the lend
    if (copy_experts.ovl_size > 0) {
        if (copy_experts.s_thread.joinable()) {
            copy_experts.s_wait_all();
        }
        synchronize();
        ggml_backend_synchronize(copy_experts.ovl_be);
        LLAMA_LOG_INFO("MTP draft pass: %zu layer uploads (%.2f GB) in this context so far\n",
            copy_experts.n_stream, copy_experts.stream_bytes/1e9);
        copy_experts.ovl_free();
    }
}

void llama_context::mtp_pass_hold(bool hold) {
    mtp_hold = hold;
    if (hold) {
        return;
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && copy_experts.s_keep) {
        mtp_pass_stream_free();
    }
    if (mtp_held_ub > 0) {
        const uint32_t ub = mtp_held_ub;
        mtp_held_ub = 0;
        mtp_pass_ub_restore(ub);
    }
}

void llama_context::mtp_chain_begin(llama_token token, const float * h) {
    GGML_ASSERT(model.mtp_chain_tok);
    synchronize();
    ggml_backend_tensor_set(model.mtp_chain_tok, &token, 0, sizeof(token));
    ggml_backend_tensor_set(model.mtp_chain_h, h, 0, ggml_nbytes(model.mtp_chain_h));
    model.mtp_chain_active = true;
}

void llama_context::mtp_chain_record(int32_t step) {
    GGML_ASSERT(model.mtp_chain_tok && step >= 0 && step < (int32_t) model.mtp_chain_out_rows.size());
    // on the stream of the device that holds the buffers, after the step's graph and before the next one
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(model.mtp_chain_tok->buffer);
    for (auto & b : backends) {
        if (ggml_backend_supports_buft(b.get(), buft) && !ggml_backend_buft_is_host(buft)) {
            ggml_backend_tensor_copy_async(b.get(), b.get(), model.mtp_chain_tok, model.mtp_chain_out_rows[step]);
            return;
        }
    }
    GGML_ABORT("no backend for the MTP chain buffers");
}

void llama_context::mtp_chain_end(llama_token * out, int32_t n) {
    synchronize();
    for (auto & b : backends) {
        ggml_backend_synchronize(b.get());
    }
    if (n > 0) {
        ggml_backend_tensor_get(model.mtp_chain_out, out, 0, n*sizeof(llama_token));
    }
    model.mtp_chain_active = false;
}

void llama_context::synchronize() {
    LC_PROF("ctx.synchronize");
    if (!sched) {
        return;
    }

    {
        const auto lc_t0 = std::chrono::steady_clock::now();
        ggml_backend_sched_synchronize(sched.get());
        // only the verify pass waits this long: start the verify end -> first draft laps here
        if (llama_prof_on() && std::chrono::steady_clock::now() - lc_t0 > std::chrono::milliseconds(2)) {
            llama_prof_lap_begin();
        }
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        graph_pool_reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        // llama-moe: the size sched_reserve uses (MoE cache slot lending: the small reserve between prompts); the full ubatch
        // here grew the small-phase buffers over the lent slots (a KV shift / copy during decode; found by review, 2026-12-06)
        const uint32_t n_tokens = std::min(cparams.n_ctx, reserve_ub > 0 ? std::min(reserve_ub, cparams.n_ubatch) : lend_ub > 0 ? std::min(lend_ub, cparams.n_ubatch) : cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_span(int32_t span) {
    auto it = embd_span.find(span);
    if (it == embd_span.end()) {
        return nullptr;
    }

    return it->second.data();
}

void llama_context::output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_span);
    GGML_ASSERT(backend_embd != nullptr);

    const auto spans = llama_ubatch_get_spans(ubatch);
    GGML_ASSERT((int64_t) spans.size() <= t_embd_span->ne[1]);

    const size_t n_row = t_embd_span->ne[0];
    for (size_t s = 0; s < spans.size(); ++s) {
        auto & out = embd_span[spans[s].id];
        out.resize(n_row);
        ggml_backend_tensor_get_async(backend_embd, t_embd_span, out.data(), s*n_row*sizeof(float), n_row*sizeof(float));
    }
}

float * llama_context::get_embeddings_nextn_lazy(llama_context * reader) {
    // LLAMA_NEXTN_LAZY=0: off (wait for each prompt batch before the next one is prepared)
    static const bool on = !getenv("LLAMA_NEXTN_LAZY") || atoi(getenv("LLAMA_NEXTN_LAZY")) != 0;
    if (!on || !nextn_alt || mc || cparams.embeddings_nextn_masked) {
        return nullptr;
    }
    nextn_reader = reader;
    return embd_nextn.data;
}

bool llama_context::nextn_vram_begin(uint32_t n_tokens) {
    nextn_vram_free();
    // LLAMA_NEXTN_VRAM=0: off (the rows go to host memory and back: 32 KB a token for Qwen4, 5070 Ti: ~60 ms of a 16k prompt)
    static const bool on = !getenv("LLAMA_NEXTN_VRAM") || atoi(getenv("LLAMA_NEXTN_VRAM")) != 0;
    if (!on || nextn_run_reader == nullptr || embd_nextn.data == nullptr || !cparams.embeddings_nextn || cparams.embeddings_nextn_masked ||
            cparams.pooling_type != LLAMA_POOLING_TYPE_NONE || n_tokens <= 64 || n_tokens <= nextn_run_reader->cparams.n_ubatch ||
            nextn_run_reader->model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    ggml_backend_dev_t dev = model.dev_output();
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || nextn_run_reader->model.dev_output() != dev) {
        return false;
    }
    // the reader's compute buffers and temporaries need room beside it
    const size_t size = ggml_row_size(GGML_TYPE_F32, model.hparams.n_embd_out())*((size_t) n_tokens + 1);
    size_t dfree = 0, total = 0;
    ggml_backend_dev_memory(dev, &dfree, &total);
    if (dfree < size + ((size_t) 512 << 20)) {
        return false;
    }
    nextn_vr.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), size));
    if (!nextn_vr.buf) {
        return false;
    }
    nextn_vr.host   = embd_nextn.data - model.hparams.n_embd_out();
    nextn_vr.n_rows = (int64_t) n_tokens + 1;
    nextn_vr.lead   = false;
    return true;
}

void llama_context::nextn_vram_free() {
    if (nextn_vr.buf) {
        synchronize();
        nextn_run_reader->synchronize();
        // graphs that point into the buffer are not reused
        nextn_vr = {};
    }
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }

    // llama-moe: the output buffer now, not in the first prompt: 1 GiB of pinned RAM for Qwen4 with layer-major prompts took 1.2-1.5 s there (5070 Ti box)
    if (value && !masked && !copy_experts.s_map && !copy_experts.s_read) {
        synchronize();
        output_reserve(n_seq_max());
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    {
    LC_PROF("pu.mctx_apply");
    if (mctx && !lm_skip_apply && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    }

    // MoE cache GPU fetch: the previous decode graph's experts are read and this ubatch's slot maps uploaded, before a graph
    // is rebuilt (which may reuse the outputs' memory)
    if (mc) {
        mc->fetch_begin(ubatch.n_tokens);
    }

    // the batches that stage only the experts they use have their own streaming threshold; the graph and the copy callbacks read both
    if (moe_chunks && stream_bytes > 0) {
        if (stream_base_tokens < 0) {
            stream_base_tokens = moe_chunks->max_tokens;
        }
        moe_chunks->used_now   = stream_used_on(ubatch.n_tokens);
        moe_chunks->max_tokens = moe_chunks->used_now ? std::min<int64_t>(stream_base_tokens, ubatch.n_tokens - 1) : stream_base_tokens;
    }

    // the MoE cache's hybrid gate may have switched its CPU path on or off: the graph changes
    const bool moe_graph_change = mc && mc->take_graph_change(moe_gate_seen);

    // LLAMA_GRAPH_POOL: a pooled graph of this shape (or a free scheduler) is swapped in first. With a MoE cache, a pooled
    // graph is not reused after the gate switched, and its hybrid registrations (the tensors the per-layer callbacks read)
    // are replayed
    if (moe_graph_change) {
        graph_pool_reset();
    }
    if (!graph_pool.empty() && ubatch.n_tokens > 8) {
        graph_pool_main();
    }
    if (!graph_pool.empty() && ubatch.n_tokens <= 8 && !graph_reuse_disable && !moe_graph_change) {
        if (graph_pool_swap(ubatch, mctx, gtype) && mc) {
            moe_replay_regs(get_gf_res_prev());
        }
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);
    llama_prof_lap("lap.d_ubatch_to_reuse");
    llama_prof_scope lc_prof_reuse("pu.reuse_check_or_build");

    if (!graph_reuse_disable && !moe_graph_change && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        // the MoE cache's prefill share registrations may have been replaced by another large-batch graph
        if (mc && ubatch.n_tokens > 8) {
            moe_replay_regs(res);
        }

        n_reused++;
    } else {
        for (int attempt = 0; ; ++attempt) {
            gf_res_prev_active = nullptr;
            res->reset();

            ggml_backend_sched_reset(sched.get());
            ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

            //const auto t_start_us = ggml_time_us();

            const auto bparams = attempt == 0 ? gparams : graph_params(res, ubatch, mctx, gtype);
            LC_PROF(ggml_graph_n_nodes(res->get_gf()) > 2000 || bparams.ubatch.n_tokens > 64 ? "pu.rebuild.tgt_or_big" : "pu.rebuild.small");
            gf = model.build_graph(bparams);

            //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

            if (!gf) {
                LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }

            llama_prof_scope lc_prof_alloc(bparams.ubatch.n_tokens > 64 || ggml_graph_n_nodes(gf) > 2000 ? "pu.sched_alloc.tgt_or_big" : "pu.sched_alloc.small");
            if (ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                break;
            }
            // out of device memory: a pooled scheduler's own buffers can go, the main one has the worst case reserved
            if (attempt > 0 || !graph_pool_give_up()) {
                LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
            res = get_gf_res_prev();
        }

        gf_res_prev_active = res;
    }

    // MoE cache GPU fetch: the outputs the next ubatch reads are this graph's (a reserve may have registered its own since)
    if (mc) {
        for (const auto & r : res->moe_hyb_regs) {
            if (r.fids != nullptr) {
                mc->fetch_register_ids(r.il, r.fids);
            }
        }
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        llama_prof_lap("lap.d_reuse");
        lc_prof_reuse.~llama_prof_scope(); new (&lc_prof_reuse) llama_prof_scope("pu.set_inputs");
        if (nextn_reader) {
            // the previous batch may still run: the graph above was built meanwhile, from here on its memory is written
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched.get()); ++i) {
                ggml_backend_synchronize(ggml_backend_sched_get_backend(sched.get(), i));
            }
        }
        ggml_backend_sched_wait_input_copies(sched.get()); // GGML_SCHED_BATCH_INPUTS=2
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    llama_prof_lap("lap.d_set_inputs");
    lc_prof_reuse.~llama_prof_scope(); new (&lc_prof_reuse) llama_prof_scope(ggml_graph_n_nodes(res->get_gf()) > 2000 ? "pu.graph_compute.tgt" : "pu.graph_compute.dft");
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (mc) {
        mc->fetch_end(); // GPU fetch: read the graph's selected experts behind it
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    auto * t_embd_span = ubatch.span ? res->get_embd_span() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd_span) {
        output_embd_spans(ubatch, t_embd_span);
    } else if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

const ggml_tensor * llama_dsv41_engram_rows(const llama_model & model, const llama_memory_context_i * mctx, const llama_ubatch & ub,
        int32_t il, std::vector<int32_t> & out);   // models/deepseek41.cpp

int llama_context::decode_layer_major(llama_memory_context_i * mctx, uint32_t n_tokens_all, uint32_t n_outputs_all, bool has_samplers) {
    static const int lm_env = getenv("LLAMA_LAYER_MAJOR") ? atoi(getenv("LLAMA_LAYER_MAJOR")) : 0;
    if (lm_env <= 0) {
        return 1;
    }
    // DSpark layer inputs (embeddings_layer_inp: one flag per layer, sized even when none is asked for) are not extracted here
    const bool layer_inp = std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
    // model builders with layer windows: deepseek41, qwen4exp; the main model's graph only (an MTP draft context builds the MTP
    // head, which has no windows: each of its ubatches would run once per window)
    const bool arch_ok = (model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_QWEN4EXP) &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    if (n_tokens_all <= cparams.n_ubatch || n_tokens_all <= 32 || !arch_ok ||
            cparams.embeddings || layer_inp || n_outputs_all > n_tokens_all) {
        static int n_skip_log = 0;
        if (n_tokens_all > cparams.n_ubatch && n_skip_log++ < 4) {
            LLAMA_LOG_WARN("%s: layer-major: not eligible (arch %d, samplers %d, embeddings %d, nextn %d, layer inputs %zu, %u tokens, ubatch %u)\n",
                __func__, (int) model.arch, (int) has_samplers, (int) cparams.embeddings, (int) cparams.embeddings_nextn,
                (size_t) layer_inp, n_tokens_all, cparams.n_ubatch);
        }
        return 1;
    }
    const int32_t n_layer = (int32_t) model.hparams.n_layer();
    const int64_t t0_us   = ggml_time_us();

    // a memory type without layer-major support refuses lm_save: token-major, nothing applied yet (the real save follows the
    // apply below)
    if (!mctx->lm_save(0)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            LLAMA_LOG_WARN("%s: layer-major: memory type not supported, token-major\n", __func__);
        }
        return 1;
    }

    // 1. apply every ubatch in order, keeping each one's view of the memory
    std::vector<llama_ubatch> ubs;
    std::vector<int32_t>      n_out;
    do {
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
            return -3;
        }
        if (!mctx->lm_save(ubs.size())) {
            GGML_ABORT("layer-major: lm_save failed after the first ubatch");
        }
        const auto & ub = mctx->get_ubatch();
        ubs.push_back(ub);
        int32_t no = 0;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            no += n_outputs_all == n_tokens_all ? 1 : (ub.output[i] != 0);
        }
        n_out.push_back(no);
    } while (mctx->next());

    const size_t n_ub = ubs.size();
    std::vector<llm_graph_carry> carry(n_ub);
    // LLAMA_LM_CARRY_VRAM_MIB=N (test switch, default 0): carries kept in VRAM up to N MiB (copied on the device), the rest in
    // pinned host memory as before (6 GB card, 32k Qwen4 prompt: ~80 GB of carries crossed the link per prompt)
    static const size_t carry_vram_max = llama_lm_carry_vram_mib() << 20;
    size_t carry_vram = 0;
    size_t n_carry_dev = 0, n_carry_host = 0;

    // DS4.1 Engram: a layer's table rows for every ubatch, read ahead (MADV_WILLNEED, in a thread) while the layer before runs,
    // instead of each ubatch's input setup waiting for its own. LLAMA_LM_ENGRAM_AHEAD=1 (off by default: pcbox 16k DS4.1 96.1 vs
    // 90.0 s: the random row reads share the SSD with the next layer's expert reads, and the layer before slows by as much)
    static const bool eng_ahead = getenv("LLAMA_LM_ENGRAM_AHEAD") && atoi(getenv("LLAMA_LM_ENGRAM_AHEAD")) != 0;
    std::map<int32_t, std::vector<int32_t>> eng_rows;
    const ggml_tensor * eng_table = nullptr;
    for (int32_t il = 0; eng_ahead && il < (int32_t) model.hparams.n_layer(); ++il) {
        std::vector<int32_t> rows;
        for (size_t k = 0; k < ubs.size(); ++k) {
            mctx->lm_select(k);
            const ggml_tensor * t = llama_dsv41_engram_rows(model, mctx, ubs[k], il, rows);
            if (t == nullptr) {
                break;
            }
            eng_table = t;
        }
        if (!rows.empty()) {
            eng_rows[il] = std::move(rows);
        }
    }
    std::thread eng_thread;
    const auto eng_join = [&]() {
        if (eng_thread.joinable()) {
            eng_thread.join();
        }
    };
    const auto eng_issue = [&](int32_t il) {
        const auto it = eng_rows.find(il);
        if (it == eng_rows.end()) {
            return;
        }
        eng_join();
        eng_thread = std::thread([eng_table, rows = &it->second]() {
            llama_prefetch_rows(eng_table, rows->data(), rows->size());
        });
    };
    const int32_t w = std::max(1, lm_env);
    const auto gtype = ctx_type_to_graph_type(cparams.ctx_type);

    const auto fail = [&](ggml_status status) {
        // later ubatches hold partial layers: drop the whole prompt
        llama_pos pos_min[LLAMA_MAX_SEQ];
        std::fill(pos_min, pos_min + LLAMA_MAX_SEQ, std::numeric_limits<llama_pos>::max());
        for (const auto & ub : ubs) {
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                pos_min[ub.seq_id[i][0]] = std::min(pos_min[ub.seq_id[i][0]], ub.pos[i]);
            }
        }
        mctx->lm_select(n_ub - 1);
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (pos_min[s] != std::numeric_limits<llama_pos>::max()) {
                LLAMA_LOG_WARN("%s: layer-major: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);
                memory->seq_rm(s, pos_min[s], -1);
            }
        }
        eng_join();
        lm_il0 = 0; lm_il1 = -1; lm_carry = nullptr; lm_skip_apply = false; lm_tail_ub = -1;
        copy_experts.s_keep = false;
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            default:                       return -3;
        }
    };

    // LLAMA_LM_INPUT_CACHE_MIB=N (512 with the automatic Qwen4 layer-major prompts, else 0): Qwen4: a ubatch's inputs (the pooled-key mask of the sparse attention
    // layers, 1-32 MB, and the index tensors) stay on the device after their first upload: they are the same in every window of
    // the same kind, and each upload waited behind the next layer's experts on the copy engine (16k prompt, ~20 ms per sparse layer)
    static const size_t in_cache_max = getenv("LLAMA_LM_INPUT_CACHE_MIB") ? (size_t) std::max(0, atoi(getenv("LLAMA_LM_INPUT_CACHE_MIB"))) << 20 : 0;
    // LLAMA_LM_RESERVE=1 (test switch): the graph allocator is sized once per sparse window for its largest ubatch: the shapes
    // grow with the KV cells in use, and each growth waited for the GPU
    static const bool lm_reserve = getenv("LLAMA_LM_RESERVE") && atoi(getenv("LLAMA_LM_RESERVE")) != 0;
    const bool lm_q4 = model.arch == LLM_ARCH_QWEN4EXP && w == 1;
    struct in_cache_guard {
        llama_context * ctx; ggml_backend_sched_input_cache_t c;
        ~in_cache_guard() {
            if (!c) return;
            ggml_backend_sched_synchronize(ctx->sched.get());
            ggml_backend_sched_set_input_cache(ctx->sched.get(), nullptr, 0);
            size_t sz, nh, nm;
            ggml_backend_sched_input_cache_stats(c, &sz, &nh, &nm);
            static int n_log = 0;
            if (n_log++ < 8) {
                LLAMA_LOG_WARN("decode_layer_major: input cache: %zu MiB, %zu hits, %zu misses\n", sz >> 20, nh, nm);
            }
            ggml_backend_sched_input_cache_free(c);
        }
    } in_cache { this, lm_q4 && in_cache_max > 0 ? ggml_backend_sched_input_cache_new(in_cache_max) : nullptr };
    size_t k_big = 0;   // the last ubatch with the full token count: the largest graph
    for (size_t k = 0; k < n_ub; ++k) {
        if (ubs[k].n_tokens == ubs[0].n_tokens) {
            k_big = k;
        }
    }

    // 2. window by window, every ubatch in order; with layer streaming each window's experts are staged once for all ubatches
    lm_skip_apply = true;
    copy_experts.s_keep = true;
    copy_experts.s_cur = copy_experts.s_have = -1;
    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;
    for (int32_t il0 = 0; il0 < n_layer; il0 += w) {
        const int32_t il1  = std::min(n_layer, il0 + w);
        const bool    last = il1 >= n_layer;
        if (il0 == 0) {
            for (int32_t il = 0; il < il1; ++il) {
                eng_issue(il);
            }
        }
        for (int32_t il = il1; il < std::min(n_layer, il1 + w); ++il) {
            eng_issue(il);   // the next window's
        }
        if (lm_reserve && lm_q4 && il0 > 0 && !last && n_ub > 2 && !model.hparams.is_recr(il0)) {
            LC_PROF("ctx.decode.lm_reserve");
            mctx->lm_select(k_big);
            lm_il0 = il0; lm_il1 = il1; lm_carry = &carry[k_big];
            n_outputs = n_out[k_big];
            ggml_backend_sched_reset(sched.get());
            for (auto & r : gf_res_prev) {
                r->reset();
            }
            gf_res_prev_active = nullptr;
            auto * rr = gf_res_reserve.get();
            const auto gp = graph_params(rr, ubs[k_big], mctx, gtype);
            rr->reset();
            auto * gfr = model.build_graph(gp);
            if (!gfr || !ggml_backend_sched_reserve(sched.get(), gfr)) {
                return fail(GGML_STATUS_ALLOC_FAILED);
            }
        }
        for (size_t k = 0; k < n_ub; ++k) {
            if (!mctx->lm_select(k)) {
                GGML_ABORT("layer-major: lm_select failed");
            }
            lm_il0 = il0; lm_il1 = il1; lm_carry = &carry[k];
            n_outputs = n_out[k];
            if (in_cache.c) {
                // what decides a window's inputs: the ubatch, and which inputs its layer uses
                const uint64_t kind = (model.hparams.is_recr(il0) ? 1 : 0) | (model.hparams.is_ple(il0) ? 2 : 0) | (il0 == 0 ? 4 : 0) | (last ? 8 : 0);
                // carries kept in host memory are inputs too, and differ from window to window: no cache for that ubatch
                bool dev_carry = true;
                for (const auto & [name, it] : carry[k].items) {
                    dev_carry = dev_carry && it.dbuf != nullptr;
                }
                ggml_backend_sched_set_input_cache(sched.get(), dev_carry ? in_cache.c : nullptr, k*16 + kind);
            }
            lm_tail_ub = k + 2 >= n_ub ? (int32_t) k : -1;

            static const bool lm_tr = getenv("LLAMA_LM_TRACE") && atoi(getenv("LLAMA_LM_TRACE")) != 0;
            const int64_t tw0 = ggml_time_us();
            ggml_status status;
            const llm_graph_result * res;
            {
                LC_PROF("ctx.decode.lm_window");
                res = process_ubatch(ubs[k], gtype, mctx, status);
            }
            if (lm_tr) {
                const int64_t tw1 = ggml_time_us();
                ggml_backend_sched_synchronize(sched.get());
                LLAMA_LOG_WARN("lm-trace win   l=%2d k=%2zu issue %.1f ms gpu-wait %.1f ms\n", il0, k, (tw1 - tw0)/1e3, (ggml_time_us() - tw1)/1e3);
            }
            if (!res) {
                return fail(status);
            }

            if (!last) {
                // carries kept in VRAM: allocated on the first window, device-to-device copies after the batch's compute.
                // LLAMA_LM_ASYNC_CARRY=1 (test switch): once every carry of this ubatch has its VRAM buffer, the copies are queued
                // on the compute stream (in order with the next graph) and the host does not wait: it builds the next ubatch's
                // graph while this one runs (16 GB card, 32k: ~65 waits a second, ~3 ms GPU idle each). The window's last ubatch
                // still waits (the next window's expert staging)
                static const bool async_carry = getenv("LLAMA_LM_ASYNC_CARRY") && atoi(getenv("LLAMA_LM_ASYNC_CARRY")) != 0;
                bool ready = async_carry && carry_vram_max > 0 && k + 1 < n_ub && !res->t_carry_out.empty();
                for (const auto & [name, t] : res->t_carry_out) {
                    if (!ready) {
                        break;
                    }
                    const auto it = carry[k].items.find(name);
                    ready = it != carry[k].items.end() && it->second.dbuf != nullptr && it->second.size == ggml_nbytes(t);
                }
                if (ready) {
                    LC_PROF("ctx.decode.lm_async_copy");
                    for (const auto & [name, t] : res->t_carry_out) {
                        auto & it = carry[k].items[name];
                        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                        ggml_backend_tensor_copy_async(be, be, t, &it.dt);
                    }
                    continue;
                }
                {
                    LC_PROF("ctx.decode.lm_sync");
                    ggml_backend_sched_synchronize(sched.get());
                }
                bool all_dev = carry_vram_max > 0;
                for (const auto & [name, t] : res->t_carry_out) {
                    auto & it = carry[k].items[name];
                    const size_t nb = ggml_nbytes(t);
                    if (carry_vram_max > 0 && it.dbuf == nullptr && it.size == 0 && carry_vram + nb <= carry_vram_max) {
                        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                        ggml_backend_buffer_type_t db = be ? ggml_backend_get_default_buffer_type(be) : nullptr;
                        // only while 256 MiB stay free beside it (the backend's memory pool grows with the batch's temporaries)
                        ggml_backend_dev_t ddev = be ? ggml_backend_get_device(be) : nullptr;
                        size_t dfree = 0, dtotal = 0;
                        if (ddev) {
                            ggml_backend_dev_memory(ddev, &dfree, &dtotal);
                        }
                        const bool room = dfree > nb + ((size_t) 256 << 20);
                        it.dbuf = room && db && !ggml_backend_buft_is_host(db) ? ggml_backend_buft_alloc_buffer(db, nb) : nullptr;
                        if (it.dbuf) {
                            carry_vram += ggml_backend_buffer_get_size(it.dbuf);
                            it.dt = *t;
                            it.dt.buffer = it.dbuf;
                            it.dt.data   = ggml_backend_buffer_get_base(it.dbuf);
                            it.dt.view_src = nullptr;
                            it.dt.extra  = nullptr;
                            it.type = t->type;
                            for (int d = 0; d < 4; ++d) {
                                it.ne[d] = t->ne[d];
                            }
                            it.size = nb;
                            n_carry_dev++;
                        }
                    }
                    if (it.dbuf && it.size == nb) {
                        ggml_backend_tensor_copy(t, &it.dt);
                    } else {
                        all_dev = false;
                    }
                }
                if (all_dev) {
                    continue;
                }
                LC_PROF("ctx.decode.lm_readback");
                for (const auto & [name, t] : res->t_carry_out) {
                    auto & it = carry[k].items[name];
                    if (it.dbuf) {
                        continue;
                    }
                    if (it.size == 0) {
                        n_carry_host++;
                    }
                    it.type = t->type;
                    for (int d = 0; d < 4; ++d) {
                        it.ne[d] = t->ne[d];
                    }
                    const size_t nb = ggml_nbytes(t);
                    if (it.size != nb) {
                        // pinned host memory: both copies at the link's speed (the carries are ~100 MB per window graph)
                        if (it.buf) {
                            ggml_backend_buffer_free(it.buf);
                            it.buf = nullptr;
                        }
                        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                        ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : nullptr;
                        ggml_backend_buffer_type_t hb = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
                        it.buf = hb ? ggml_backend_buft_alloc_buffer(hb, nb) : nullptr;
                        if (it.buf) {
                            it.data = (uint8_t *) ggml_backend_buffer_get_base(it.buf);
                        } else {
                            it.vec.resize(nb);
                            it.data = it.vec.data();
                        }
                        it.size = nb;
                    }
                    ggml_backend_tensor_get(t, it.data, 0, nb);
                    // LLAMA_LM_HASH=1 (diagnostic): a hash of each carry, to find where two runs part
                    static const bool lm_hash = getenv("LLAMA_LM_HASH") && atoi(getenv("LLAMA_LM_HASH")) != 0;
                    if (lm_hash) {
                        uint64_t h = 1469598103934665603ull;
                        for (size_t b = 0; b < nb; ++b) {
                            h = (h ^ it.data[b]) * 1099511628211ull;
                        }
                        LLAMA_LOG_WARN("lm-hash l=%2d k=%zu %s %016llx\n", il0, k, name.c_str(), (unsigned long long) h);
                    }
                }
                continue;
            }

            // last window: the outputs, as the token-major loop extracts them (logits, samplers, MTP states)
            auto * t_logits = res->get_logits();
            if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubs[k], sampling.samplers)) {
                ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
                GGML_ASSERT(backend_res != nullptr);
                const int64_t n_vocab = model.vocab.n_tokens();
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits.data + n_outputs_prev*n_vocab, 0, n_outputs*n_vocab*sizeof(float));
            }
            // backend samplers: the last window builds them (build_sampling needs the logits), as the token-major loop copies them
            if (has_samplers) {
                const size_t stride = model.vocab.n_tokens();
                copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
                copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
                copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
                copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
            }
            // the MTP head's hidden states, as the token-major loop extracts them (the last window builds the MTP stash)
            auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs      : (int64_t) ubs[k].n_tokens;
            const int64_t offset = masked ? n_outputs_prev : n_tokens_prev;
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);
                const uint32_t n_embd_h = model.hparams.n_embd_out();
                GGML_ASSERT((offset + n_rows)*n_embd_h <= (int64_t) embd_nextn.size);
                const size_t rb = n_embd_h*sizeof(float);
                if (k == 0) {
                    nextn_vram_begin(n_tokens_all);
                }
                if (nextn_vr.buf) {
                    GGML_ASSERT(t_h_nextn->type == GGML_TYPE_F32 && ggml_is_contiguous(t_h_nextn) && ggml_nbytes(t_h_nextn) == n_rows*rb);
                    ggml_tensor dt = *t_h_nextn;
                    dt.buffer    = nextn_vr.buf.get();
                    dt.data      = (char *) ggml_backend_buffer_get_base(nextn_vr.buf.get()) + (offset + 1)*rb;
                    dt.view_src  = nullptr;
                    dt.view_offs = 0;
                    dt.extra     = nullptr;
                    ggml_backend_tensor_copy_async(backend_h, backend_h, t_h_nextn, &dt);
                    const int64_t n_first = std::min<int64_t>(n_rows, 64 - offset);
                    if (n_first > 0) {
                        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data + offset*n_embd_h, 0, n_first*rb);
                    }
                    // the last rows: the next batch pairs with the last one, a checkpoint shortly before the end with an earlier one
                    const int64_t n_last = std::min<int64_t>(n_rows, 8);
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data + (offset + n_rows - n_last)*n_embd_h, (n_rows - n_last)*rb, n_last*rb);
                } else {
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data + offset*n_embd_h, 0, n_rows*rb);
                }
                if (!masked) {
                    GGML_ASSERT(ubs[k].data && ubs[k].data->batch_idxs.size() == ubs[k].n_tokens);
                    GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
                    embd_batch_idxs.insert(embd_batch_idxs.end(), ubs[k].data->batch_idxs.begin(), ubs[k].data->batch_idxs.end());
                }
            }
            n_outputs_prev += n_outputs;
            n_tokens_prev  += ubs[k].n_tokens;
        }
    }

    eng_join();
    // the memory as the token-major loop leaves it: the last ubatch's view
    mctx->lm_select(n_ub - 1);
    lm_il0 = 0; lm_il1 = -1; lm_carry = nullptr; lm_skip_apply = false;
    copy_experts.s_keep = false;

    static int n_log = 0;
    if (n_log++ < 8) {
        LLAMA_LOG_WARN("%s: layer-major: %u tokens in %zu ubatches, %d-layer windows, %.1f ms (carries: %zu in VRAM, %.0f MiB; %zu in host memory)\n",
            __func__, n_tokens_all, n_ub, w, (ggml_time_us() - t0_us)/1000.0, n_carry_dev, carry_vram/1048576.0, n_carry_host);
    }
    return 0;
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    LC_PROF("ctx.decode");
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }
    // LLAMA_KV_ONDEMAND / layer-major VRAM carries (test switches): a call of several ubatches (a prompt) gives its temporaries
    // back from the backend's memory pool when it ends. With slot lending a prompt's temporaries sit in lent VRAM; this context
    // (the target, or the MTP draft's pass over the same prompt) must not keep them past the lend's restore (2026-12-19: the
    // draft's pool kept its prompt temporaries, the next request's restore then left too little and cuMemCreate failed)
    struct pool_trim_guard {
        llama_context * ctx; bool on; uint32_t n;
        ~pool_trim_guard() {
            if (!on) return;
            ctx->synchronize();
            for (auto * be : ctx->backend_ptrs) {
                ggml_backend_dev_t dev = ggml_backend_get_device(be);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    auto ftrim = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pool_trim");
                    if (ftrim) ftrim(be);
                }
            }
            lc_od_dbg_free("pool trimmed", ctx, (int) ctx->cparams.ctx_type, n);
        }
    };
    nextn_vram_free();   // the last prompt's rows, before their (lent) memory is needed again
    if (mtp_tgt && mtp_tgt->nextn_vr.buf && mtp_tgt->nextn_run_reader == this && !mtp_tgt->nextn_vr.lead && !batch_inp.tokens.empty() &&
            batch_inp.tokens[0].state_ref == mtp_tgt->nextn_vr.host) {
        // the caller has written the row in front of the batch by now
        ggml_tensor t = {};
        t.type   = GGML_TYPE_F32;
        t.ne[0]  = model.hparams.n_embd_out();
        t.ne[1]  = t.ne[2] = t.ne[3] = 1;
        t.nb[0]  = sizeof(float);
        t.nb[1]  = t.nb[2] = t.nb[3] = t.ne[0]*sizeof(float);
        t.buffer = mtp_tgt->nextn_vr.buf.get();
        t.data   = ggml_backend_buffer_get_base(t.buffer);
        ggml_backend_tensor_set(&t, mtp_tgt->nextn_vr.host, 0, t.nb[1]);
        mtp_tgt->nextn_vr.lead = true;
    }
    static const bool pool_trim_on = (getenv("LLAMA_KV_ONDEMAND") && atoi(getenv("LLAMA_KV_ONDEMAND")) != 0) ||
        llama_lm_carry_vram_mib() > 0;
    // more than 64 tokens: prompt work only (decode steps carry at most a few drafts); the MTP draft passes over a prompt in
    // pieces of its n_batch, each at most one ubatch
    // LLAMA_POOL_TRIM_MIN=N (default 512): short prompts keep the pool: the next decode would allocate it again (5090, GSM8K: 121 ->
    // 126 draft rounds/s, 2026-12-24). Not while slots are lent: the pool's memory is theirs
    static const size_t pool_trim_min = getenv("LLAMA_POOL_TRIM_MIN") ? (size_t) std::max(0, atoi(getenv("LLAMA_POOL_TRIM_MIN"))) : 512;
    const size_t n_trim = batch_inp.tokens.size();
    const bool lent_out = mc && mc->flex_size() > 0 && !mc->flex_in();
    pool_trim_guard ptg { this, pool_trim_on && (n_trim > pool_trim_min || (n_trim > 64 && lent_out)), (uint32_t) n_trim };
    // LLAMA_MTP_UBATCH_LENT=N (test switch): the MTP draft's pass over a prompt runs in N-token ubatches while the shared
    // expert cache's slots are lent (the target's prompt just ended; that VRAM is free until the target's next small batch),
    // then its compute buffers go back to the small ubatch before the call returns (the target restores the lent slots next)
    static const uint32_t mtp_ub_lent = getenv("LLAMA_MTP_UBATCH_LENT") ? (uint32_t) std::max(0, atoi(getenv("LLAMA_MTP_UBATCH_LENT"))) : 0;
    struct mtp_ub_guard {
        llama_context * ctx; uint32_t ub_small = 0;
        ~mtp_ub_guard() {
            if (ub_small == 0) return;
            if (ctx->mtp_hold) {
                ctx->mtp_held_ub = ub_small;
                return;
            }
            ctx->mtp_pass_ub_restore(ub_small);
        }
    };
    mtp_ub_guard mug { this, 0 };
    // the cache that lent its slots: the shared one, or the target's own (a draft head that is all in VRAM)
    llama_moe_cache * const mtp_lmc = mc ? mc : mtp_tgt ? mtp_tgt->mc : nullptr;
    // the target's prompt is done: its staged layer goes first; then room for this context's staged layer and larger compute
    // buffers (~330 MiB at 1024 tokens), else the pass keeps its small ubatches (a deep context leaves little to lend)
    const auto mtp_lent_room = [&]() {
        if (mtp_tgt) {
            auto & src = mtp_tgt->copy_experts;
            if (src.ovl_be && src.ovl_size > 0) {
                mtp_tgt->synchronize();
                if (src.s_thread.joinable()) {
                    src.s_wait_all();
                }
                ggml_backend_synchronize(src.ovl_be);
                src.ovl_free();
                src.s_cur = src.s_have = -1;
            }
        }
        for (auto * be : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t dfree = 0, total = 0;
                ggml_backend_dev_memory(dev, &dfree, &total);
                return dfree >= stream_bytes + ((size_t) 448 << 20)*std::max<size_t>(1, mtp_ub_lent/1024);
            }
        }
        return false;
    };
    if (mtp_held_ub > 0) {
        mug.ub_small = mtp_held_ub; // the next call of a held pass: already at the larger ubatch
        mtp_held_ub  = 0;
    } else if (mtp_ub_lent > cparams.n_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && mtp_lmc && batch_inp.tokens.size() > cparams.n_ubatch &&
            !mtp_lmc->flex_in() && mtp_lmc->flex_size() > 0 && mtp_lent_room()) {
        mug.ub_small = cparams.n_ubatch;
        cparams.n_ubatch = std::min<uint32_t>(mtp_ub_lent, cparams.n_batch);
        sched_need_reserve = true;
        lc_od_dbg_free("mtp ub lent", this, (int) cparams.ctx_type, cparams.n_ubatch);
    }
    // LLAMA_MTP_STREAM_ONCE=1 (test switch): the MTP context's graphs stream one layer (its own), so its staged copy (every
    // expert of the layer, independent of the cache) serves all ubatches of this call: uploaded once instead of per ubatch
    static const bool mtp_stream_once = getenv("LLAMA_MTP_STREAM_ONCE") && atoi(getenv("LLAMA_MTP_STREAM_ONCE")) != 0;
    struct stream_keep_guard {
        llama_context * ctx; bool on;
        ~stream_keep_guard() {
            if (!on || ctx->mtp_hold) return;
            ctx->mtp_pass_stream_free();
        }
    };
    const bool stream_held = copy_experts.s_keep && mtp_hold; // staged by an earlier call of a held pass
    // against the small ubatch: a prompt that fits one lent ubatch (513-1024 tokens) stages the layer too, and its ~430 MiB have to go
    // before the target takes the lent slots back (8 GB cards: the next small allocation found no memory)
    stream_keep_guard skg { this, mtp_stream_once && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && stream_bytes > 0 &&
        batch_inp.tokens.size() > (mug.ub_small > 0 ? mug.ub_small : cparams.n_ubatch) && !copy_experts.s_keep };
    if (stream_held) {
        skg.on = true;
    } else if (skg.on) {
        copy_experts.s_keep = true;
        copy_experts.s_cur = copy_experts.s_have = -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    bool balloc_ok;
    {
        LC_PROF("ctx.decode.balloc");
        balloc_ok = balloc->init(batch_inp, vocab, output_all);
    }
    if (!balloc_ok) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    if (n_tokens_all > cparams.n_batch) {
        LLAMA_LOG_ERROR("%s: n_tokens = %u exceeds n_batch = %u\n",
                __func__, n_tokens_all, cparams.n_batch);
        return -1;
    }

    if (llm_graph_pools_spans(cparams) && balloc->get_n_spans() > LLAMA_MAX_POOL_SPANS) {
        LLAMA_LOG_ERROR("%s: too many spans to pool, n_spans = %u > %d\n", __func__, balloc->get_n_spans(), LLAMA_MAX_POOL_SPANS);
        return -1;
    }

    // a span cannot be split over two ubatches
    if (output_all && balloc->has_spans() && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: a batch with spans is read in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens_all, cparams.n_ubatch);
        return -1;
    }

    if (!cparams.causal_attn && n_tokens_all > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: non-causal attention requires n_ubatch >= n_tokens (n_ubatch = %u, n_tokens = %u)\n",
                __func__, cparams.n_ubatch, n_tokens_all);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty() || !embd_span.empty()) {
        synchronize();
    }
    embd_seq.clear();
    embd_span.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    if (mc && flex_ub > 0 && (uint32_t) n_tokens_all <= flex_ub) {
        // the first small batch after the one that restored the lent slots (so after the prompt's first token): the experts
        // the lend evicted go back (LLAMA_MOE_LEND_REFILL)
        LC_PROF("ctx.decode.refill");
        mc->refill_step(n_tokens_all);
    }
    if (mc && flex_ub > 0 && (uint32_t) n_tokens_all > flex_ub && reserve_ub > 0 && llama_kv_vram_give()) {
        // KV on demand: the prompt's KV pages first, while the expert cache can give them (it refuses while its slots are lent)
        LC_PROF("ctx.decode.kv_od_prepare");
        llama_kv_od_prepare((uint32_t) n_tokens_all);
    }
    // KV on demand: at a deep context the pools may no longer hold what a large prompt ubatch borrows (its compute buffers and the
    // staged layer; 6 GB card, 48k of 64k: the staging buffer found no room). This prompt then runs in flex_ub-token ubatches in
    // the memory reserved for them, nothing lent
    struct ub_guard {
        llama_context * ctx; uint32_t ub = 0;
        ~ub_guard() { if (ub) { ctx->cparams.n_ubatch = ub; } }
    } ubg { this };
    // a follow-up turn's 9..32 tokens can select more experts than a layer's pool holds (small cards): such layers ran on the CPU from
    // the experts' file mapping, which in store mode is not in RAM (24 tokens: 5-20 s at 16-22 GB of RAM). In ubatches of 8
    // tokens they take the decode path (LLAMA_MOE_SMALL_SPLIT=0: off)
    static const bool small_split = !getenv("LLAMA_MOE_SMALL_SPLIT") || atoi(getenv("LLAMA_MOE_SMALL_SPLIT")) != 0;
    ub_guard ubs { this };   // apart from ubg: the slots lent to the last prompt are still restored below
    if (mc && small_split && cparams.causal_attn && n_tokens_all <= 32) {
        const uint32_t fit = mc->pool_fit(n_tokens_all);
        if (fit < (uint32_t) n_tokens_all) {
            ubs.ub = cparams.n_ubatch;
            cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, fit);
        }
    }
    if (mc && flex_ub > 0 && (uint32_t) n_tokens_all > flex_ub && reserve_ub > 0 && llama_kv_vram_give() && stream_bytes > 0 && mc->flex_in()) {
        size_t dfree = 0;
        for (auto * be : backend_ptrs) {
            ggml_backend_dev_t dev = ggml_backend_get_device(be);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                size_t total = 0;
                ggml_backend_dev_memory(dev, &dfree, &total);
                break;
            }
        }
        const size_t need = flex_growth + (size_t) copy_experts.n_sbuf*stream_bytes + ((size_t) 128 << 20);
        const size_t have = dfree + mc->flex_lendable();
        // LLAMA_LM_MIN_TOKENS=N (default 0; 1200 on 6 GB cards): up to N tokens in 256-token ubatches that copy the experts they use: streaming
        // every layer takes ~3 s at 7 GB/s however short the prompt is (600 tokens: 1.8 vs 3.7 s)
        static const uint32_t lm_min = getenv("LLAMA_LM_MIN_TOKENS") ? (uint32_t) std::max(0, atoi(getenv("LLAMA_LM_MIN_TOKENS"))) : 0;
        if ((uint32_t) n_tokens_all <= lm_min) {
            ubg.ub = cparams.n_ubatch;
            cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, std::min<uint32_t>(flex_ub, 256));
        } else if (have < need) {
            LLAMA_LOG_WARN("%s: prompt of %u tokens in ubatches of %u: %zu MiB can be borrowed, larger ones need %zu MiB\n", __func__,
                n_tokens_all, flex_ub, have >> 20, need >> 20);
            ubg.ub = cparams.n_ubatch;
            cparams.n_ubatch = std::min(cparams.n_ubatch, flex_ub);
        }
    }
    if (ubg.ub == 0) {
        LC_PROF("ctx.decode.flex_step");
        moe_flex_step((uint32_t) n_tokens_all);
    }
    // the constructor's reserves (which size the lending from the compute buffers) are done: LLAMA_RESERVE_FAST may apply
    sched_reserved_once = true;

    {
        LC_PROF("ctx.decode.sched_reserve");
        sched_reserve();
    }
    moe_flex_back((uint32_t) n_tokens_all);

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // layer-major: ubatches of equal size (at most n_ubatch). A short last ubatch (at or below the streaming threshold) takes
    // the small-batch path, which does not use the staged layer: pcbox DS4.1 16k, 365 tokens, +0.4-0.5 s per layer
    uint32_t n_ub_split = cparams.n_ubatch;
    {
        static const int lm_env = getenv("LLAMA_LAYER_MAJOR") ? atoi(getenv("LLAMA_LAYER_MAJOR")) : 0;
        if (lm_env > 0 && (model.arch == LLM_ARCH_DEEPSEEK41 || model.arch == LLM_ARCH_QWEN4EXP) &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_tokens_all > cparams.n_ubatch) {
            const uint32_t n_ub = (n_tokens_all + cparams.n_ubatch - 1)/cparams.n_ubatch;
            const uint32_t even = (n_tokens_all + n_ub - 1)/n_ub;
            const uint32_t thr  = moe_chunks ? (uint32_t) std::max<int64_t>(0, stream_base_tokens >= 0 ? stream_base_tokens : moe_chunks->max_tokens) : 0;
            if (even > thr) {
                n_ub_split = even;
            }
        }
    }

    while (true) {
        LC_PROF("ctx.decode.init_batch");
        mctx = memory->init_batch(*balloc, n_ub_split, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    nextn_gen++;
    if (output_reserve(n_outputs_all, n_tokens_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    // layer-major prompt processing: every ubatch through one layer window, then the next window
    const int lm_ret = decode_layer_major(mctx.get(), n_tokens_all, n_outputs_all, has_samplers);
    if (lm_ret != 1 && lm_ret != 0) {
        return lm_ret;
    }

    if (lm_ret == 1) do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const llm_graph_result * res;
        {
            llama_prof_lap("lap.d_decode_to_ubatch");
            LC_PROF("ctx.decode.process_ubatch");
            res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        auto * t_embd_span = cparams.embeddings && ubatch.span ? res->get_embd_span() : nullptr;

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd_span) {
            output_embd_spans(ubatch, t_embd_span);
        } else if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                if (nextn_reader) { nextn_reader->synchronize(); }   // its last decode read these rows, long ago
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs, uint32_t n_tokens) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        // llama-moe: this batch's tokens (in steps of 1024), not n_batch: layer-major prompts set n_batch to the context, 1 GiB of
        // pinned RAM at 32k for Qwen4's 32 KB rows
        // where the RAM is short; else n_batch at once (growing it for each longer prompt cost ~0.15 s at 16k)
        const bool ram_short = copy_experts.s_map || copy_experts.s_read;
        embd_nextn.size = (size_t) n_embd_out * (ram_short ? std::min<size_t>(n_batch, GGML_PAD(std::max<size_t>(n_tokens, (size_t) n_outputs_max), 1024)) : n_batch);
        // two sets of rows, used in turn: the draft reads a prompt batch's rows while the next batch runs (5 ms of copying per 2048 Qwen4 tokens
        // with the GPU idle). LLAMA_NEXTN_ALT=0: off
        static const bool alt = !getenv("LLAMA_NEXTN_ALT") || atoi(getenv("LLAMA_NEXTN_ALT")) != 0;
        nextn_alt = alt && !ram_short && n_batch <= 4096;
    } else {
        nextn_alt = false;
    }
    // unmasked: one more row in front of each set, for the caller (the draft puts the row before the batch's first one there: one block of rows)
    const size_t nextn_lead  = has_embd_nextn && !cparams.embeddings_nextn_masked ? n_embd_out : 0;
    const size_t nextn_space = (embd_nextn.size + nextn_lead) * (nextn_alt ? 2 : 1);

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + nextn_space + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);
    // llama-moe: with an MTP head the buffer also holds embd_nextn (n_batch rows: 1 GiB of pinned memory for Qwen4 with layer-major
    // prompts), and the first round that verifies one more token than any before grew it, 0.2-0.4 s each: room for 8 outputs at once
    // (and for a sampler attached later)
    size_t alloc_size = new_size;
    if (has_embd_nextn) {
        const size_t row = ((has_logits ? n_vocab : 0) + (has_embd ? n_embd_out : 0) + 2*n_vocab)*sizeof(float) + (1 + n_vocab)*sizeof(llama_token);
        const size_t fixed = (nextn_space + embd_layer_inp_float_count)*sizeof(float);
        alloc_size = std::max(new_size, fixed + (size_t) std::max<int64_t>(8, n_outputs_max)*row);
    }

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    // little RAM (experts in a file mapping, or partly on the SSD): a prompt's rows go back at the next small batch, the page cache needs them
    const bool shrink = buf_output && (copy_experts.s_map || copy_experts.s_read) && prev_size > ((size_t) 128 << 20) && new_size < prev_size/4;
    if (!buf_output || prev_size < new_size || shrink) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            if (nextn_alt) { buf_output_prev = std::move(buf_output); }
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        LC_PROF("ctx.output_realloc");
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, alloc_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, alloc_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset) + nextn_lead + (nextn_alt && (nextn_gen & 1) ? embd_nextn.size + nextn_lead : 0), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += nextn_space * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0 || mc != nullptr) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

void llama_context::graph_pool_reset() {
    if (graph_pool.empty()) {
        static const int k_env = getenv("LLAMA_GRAPH_POOL") ? atoi(getenv("LLAMA_GRAPH_POOL")) : 0;
        const int k = graph_pool_k >= 0 ? graph_pool_k : k_env;
        if (k <= 0) {
            return;
        }
        graph_pool.resize(k);
    }
    graph_pool_main(); // a reserve after the reset must use the main scheduler
    for (auto & e : graph_pool) {
        if (e.res) {
            e.res->reset();
        }
        if (e.sched) {
            ggml_backend_sched_reset(e.sched.get());
        }
        e.active = false;
    }
}

void llama_context::graph_pool_main() {
    if (sched.get() == sched_main) {
        return;
    }
    for (auto & e : graph_pool) {
        if (e.sched.get() != sched_main) {
            continue;
        }
        // as graph_pool_swap: the current pair goes to the pool, the main one comes back with its graph if still allocated
        auto & cur = gf_res_prev[n_outputs > 0];
        const bool cur_active = cur && gf_res_prev_active == cur.get();
        if (!cur) {
            cur.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
        }
        const bool main_active = e.active;
        std::swap(sched, e.sched);
        std::swap(cur, e.res);
        if (!cur) {
            cur.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
        }
        e.active = cur_active;
        e.used   = ++graph_pool_clock;
        gf_res_prev_active = main_active ? cur.get() : nullptr;
        return;
    }
}

bool llama_context::graph_pool_give_up() {
    if (graph_pool.empty()) {
        return false;
    }
    // the previous batch may still run in one of the pool's buffers
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched.get()); ++i) {
        ggml_backend_synchronize(ggml_backend_sched_get_backend(sched.get(), i));
    }
    // all entries go and half as many come back at most: the driver needs some free memory of its own (kernels are loaded at their
    // first use, and a failure there ends the process)
    const int k = sched.get() == sched_main ? 0 : (int) graph_pool.size()/2;
    graph_pool_main();
    gf_res_prev_active = nullptr;
    graph_pool.clear();
    graph_pool_k = k; // graph_pool_reset() makes no more than these again
    LLAMA_LOG_WARN("%s: out of device memory for a small batch's graph: %d pooled graphs from here on (LLAMA_GRAPH_POOL)\n", __func__, graph_pool_k);
    graph_pool_reset();
    return true;
}

bool llama_context::graph_pool_swap(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_type gtype) {
    auto & cur = gf_res_prev[n_outputs > 0];
    if (cur && gf_res_prev_active == cur.get() && cur->can_reuse(graph_params(cur.get(), ubatch, mctx, gtype))) {
        return true;
    }
    graph_pool_entry * slot = nullptr;
    for (auto & e : graph_pool) {
        if (e.active && e.res->can_reuse(graph_params(e.res.get(), ubatch, mctx, gtype))) {
            slot = &e;
            break;
        }
    }
    const bool hit = slot != nullptr;
    if (!hit) {
        // least recently used, free ones first
        for (auto & e : graph_pool) {
            if (!slot || (!e.active && slot->active) || (e.active == slot->active && e.used < slot->used)) {
                slot = &e;
            }
        }
        if (!slot->sched) {
            slot->sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                gf_res_reserve->get_max_nodes(), cparams.pipeline_parallel, cparams.op_offload));
            ggml_backend_sched_set_copy_callback(slot->sched.get(), sched_copy_experts, this);
            ggml_backend_sched_set_placed_copy_callback(slot->sched.get(), sched_placed_experts, this);
            ggml_backend_sched_set_realloc_callback(slot->sched.get(), sched_graph_realloc, this);
        }
        if (!slot->res) {
            slot->res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
        }
        slot->res->reset();
        slot->active = false;
    }
    // the current pair goes to the pool, with its graph if that graph is the one allocated in its scheduler
    const bool cur_active = cur && gf_res_prev_active == cur.get();
    if (!cur) {
        cur.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    std::swap(sched, slot->sched);
    std::swap(cur, slot->res);
    slot->active = cur_active;
    slot->used   = ++graph_pool_clock;
    gf_res_prev_active = hit ? cur.get() : nullptr;
    (hit ? n_pool_hits : n_pool_misses)++;
    return hit;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;
    graph_pool_reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, mc);
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // let devices preprocess the graph (e.g. remote devices prefetch supports_op results)
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto * graph_preprocess_fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (graph_preprocess_fn) {
            graph_preprocess_fn(dev, gf);
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    // the ubatch's state rows are in VRAM: see nextn_vram
    ggml_backend_buffer_t h_vram     = nullptr;
    size_t                h_vram_off = 0;
    if (mtp_tgt && mtp_tgt->nextn_vr.buf && ubatch.embd_state) {
        const auto &  v  = mtp_tgt->nextn_vr;
        const int64_t ne = model.hparams.n_embd_out();
        if (ubatch.embd_state >= v.host && ubatch.embd_state < v.host + v.n_rows*ne) {
            const int64_t row = (ubatch.embd_state - v.host)/ne;
            GGML_ASSERT(v.lead && v.host + row*ne == ubatch.embd_state && row + ubatch.n_tokens <= v.n_rows);
            h_vram     = v.buf.get();
            h_vram_off = row*ne*sizeof(float);
        }
    }
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ mc,
        /*.moe_chunks  =*/ moe_chunks.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.il0         =*/ lm_il0,
        /*.il1         =*/ lm_il1,
        /*.carry       =*/ lm_carry,
        /*.h_vram      =*/ h_vram,
        /*.h_vram_off  =*/ h_vram_off,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

void llama_context::moe_replay_regs(llm_graph_result * res) {
    for (const auto & r : res->moe_hyb_regs) {
        if (r.merge) {
            mc->set_merge_ids(r.il, r.mids, r.hm);
            continue;
        }
        if (r.fids != nullptr) {
            mc->fetch_register_ids(r.il, r.fids);
            continue;
        }
        if (r.ids != nullptr) {
            mc->set_prefill_layer(r.il, r.x, r.w, r.ids, (llama_moe_cache::act_type) r.act, r.limit, r.la);
        } else {
            mc->set_hybrid_layer(r.il, r.x, r.w, (llama_moe_cache::act_type) r.act, r.limit);
            mc->set_lookahead_layer(r.il, r.la);
        }
    }
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->mc && lctx->mc->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered (returning false
    // without waiting is fine: the scheduler then waits for the backend itself before its own copy)
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (dst->buffer != nullptr && st.ovl_size > 0 && std::find(st.ovl_buf, st.ovl_buf + 4, dst->buffer) != st.ovl_buf + 4) {
        // a placed copy (sched_placed_experts): any node of the split
        const auto it = lctx->stream_map.find(src);
        GGML_ASSERT(it != lctx->stream_map.end() && !lctx->mc->flex_in() && "MoE layer streaming: a placed weight outside a streamed batch");
        for (int i = 0; i < ggml_graph_n_nodes(graph) && node->src[0] != dst; ++i) {
            node = ggml_graph_node(graph, i);
        }
    }
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Pipeline copies are shared across splits. Later passes may select different experts.
    if (ggml_backend_sched_get_n_copies(lctx->sched.get()) > 1) {
        return false;
    }

    // layer streaming (prompt batches of more than 1024 tokens, whole tensors, lent slots): see stream_copy
    if (lctx->stream_bytes > 0 && st.ovl_be != nullptr && lctx->mc && !lctx->mc->flex_in()) {
        const auto it = lctx->stream_map.find(src);
        const int64_t nt = node->src[2] ? node->src[2]->ne[1] : 0;
        if (it != lctx->stream_map.end() && nt > lctx->moe_chunks->max_tokens) {
            static const bool tail_on = getenv("LLAMA_MOE_REFILL_TAIL") && atoi(getenv("LLAMA_MOE_REFILL_TAIL")) != 0;
            const ggml_tensor * ids = node->src[2];
            if (lctx->moe_chunks->used_now) {
                return lctx->stream_copy_used(backend, it->second.first, it->second.second, dst, ids, src);
            }
            if (tail_on && lctx->lm_tail_ub >= 0 && ids != nullptr && ids->type == GGML_TYPE_I32) {
                // the layer's ids are computed (they precede this split): read them for the refill after the prompt
                int64_t e0 = 0;
                const ggml_tensor * w = lctx->moe_chunks->chunk_of(src, &e0);
                st.tail_ids.resize(ggml_nbytes(ids)/sizeof(int32_t));
                ggml_backend_tensor_get_async(backend, ids, st.tail_ids.data(), 0, ggml_nbytes(ids));
                ggml_backend_synchronize(backend);
                lctx->mc->prompt_tail(w ? w : src, st.tail_ids.data(), ids->ne[0], ids->ne[1], ids->nb[0], ids->nb[1], lctx->lm_tail_ub);
            }
            return lctx->stream_copy(backend, it->second.first, it->second.second, dst);
        }
    }

    // prompt batches without the CPU share, with lent slots (they pay for the staging buffers): the range's copies go on a
    // second stream into a staging buffer of our own (two, alternating), so they run while the previous range computes; the
    // compute stream waits for them with an event. Otherwise (and LLAMA_MOE_OVERLAP=0) the scheduler's buffer, after a wait.
    const int64_t n_tok = node->src[2] ? node->src[2]->ne[ggml_n_dims(node->src[2]) > 1 ? 1 : 0] : 0;
    const bool ovl = lctx->ovl_staging > 0 && lctx->stream_bytes == 0 && lctx->mc && lctx->moe_chunks && st.ovl_be != nullptr &&
        !lctx->mc->flex_in() && !lctx->mc->prefill_enabled(n_tok) &&
        ggml_backend_get_device(backend) == ggml_backend_get_device(st.ovl_be);
    if (!ovl) {
        // the scheduler does not wait for the backend before calling the callback (see ggml_backend_sched_copy_input)
        ggml_backend_synchronize(backend);
    }
    const int64_t t_cb0 = ggml_time_us();

    // an expert range of the host experts (llama_moe_chunks): the first one reads the layer's ids, the others a copy
    int64_t e0 = 0;
    const ggml_tensor * w = lctx->moe_chunks ? lctx->moe_chunks->chunk_of(src, &e0) : nullptr;
    ggml_tensor * ids_chunk = nullptr;
    if (w != nullptr) {
        if (e0 > 0) {
            ids_chunk = node->src[2];
            GGML_ASSERT(ids_chunk->op == GGML_OP_CONT && ggml_is_contiguous(ids_chunk));
        }
    } else {
        w = src;
    }
    const ggml_tensor * ids = ids_chunk ? ids_chunk->src[0] : node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = w->ne[2];
    const int64_t e1          = e0 + src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        const int64_t t_ids0 = ggml_time_us();
        struct ids_timer { copy_experts_info & st; int64_t t0; bool on; ~ids_timer() { if (on) st.ovl_t_ids += ggml_time_us() - t0; } } it_{ st, t_ids0, ovl };
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                if (id < 0 || id >= n_expert) {
                    // a ranged MUL_MAT_ID skips them (the hot pass of a split MoE layer: the other pass's pairs)
                    GGML_ASSERT(node->op_params[GGML_MUL_MAT_ID_RANGED_PARAM] != 0);
                    continue;
                }
                st.used[id] = true;
            }
        }

        // the MoE cache's prefill share: the CPU computes some of these experts, they are not uploaded
        if (lctx->mc) {
            // store mode: the used experts not in VRAM read into the arena first (the copies and the CPU job read them there)
            lctx->mc->prefill_arena(w, st.used);
            lctx->mc->prefill_plan(backend, w, ids, st.ids_data, st.used);
        }

        st.ids = ids;
    }

    // the range's ids: the experts of the other ranges are out of range, the MUL_MAT_ID skips their pairs
    if (ids_chunk != nullptr) {
        const int32_t n_c = (int32_t) src->ne[2];
        st.ids_chunk.resize(ggml_nelements(ids));
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                st.ids_chunk[i1*ids->ne[0] + i0] = id >= e0 && id < e1 ? id - (int32_t) e0 : n_c;
            }
        }
        if (!ovl) {
            ggml_backend_tensor_set_async(backend, ids_chunk, st.ids_chunk.data(), 0, ggml_nbytes(ids_chunk));
        }
        // overlap: uploaded below on the copy stream from pinned memory. A copy from pageable memory blocks the host until
        // its stream gets there: on the compute stream that waited for the previous range's compute, so nothing overlapped
    }

    // overlap: this range's staging buffer, after the range two back (its previous user) is done; its copies on the second stream
    const int ok = st.ovl_k & 1;
    char * ovl_dst = nullptr;
    if (ovl) {
        const size_t need = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(dst->buffer), dst) + 4096;
        if (st.ovl_size < need) {
            ggml_backend_synchronize(backend);
            ggml_backend_synchronize(st.ovl_be);
            st.ovl_free();
            for (int i = 0; i < 2; ++i) {
                auto & b = st.ovl_buf[i];
                b = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(dst->buffer), std::max(need, lctx->ovl_staging));
                GGML_ASSERT(b != nullptr && "MoE overlap: staging buffer");
                ggml_backend_buffer_clear(b, 0);   // the MMQ row padding past the copies reads zeros
            }
            st.ovl_size = std::max(need, lctx->ovl_staging);
        }
        ggml_backend_event_record(st.ovl_rec[ok], backend);              // the compute stream up to the splits queued so far
        if (st.ovl_k > 0) {
            ggml_backend_event_wait(st.ovl_be, st.ovl_rec[ok ^ 1]);      // recorded one range ago: the range two back is done
        }
        ovl_dst = (char *) ggml_backend_buffer_get_base(st.ovl_buf[ok]);
        // pinned host memory for the range's ids (two slots) and the pads' zeros
        const size_t ids_need = GGML_PAD(ggml_nbytes(ids), 4096);
        if (st.ovl_host_slot < ids_need) {
            ggml_backend_synchronize(st.ovl_be);
            if (st.ovl_host) {
                ggml_backend_buffer_free(st.ovl_host);
            }
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            st.ovl_host = ggml_backend_buft_alloc_buffer(hbt ? hbt : ggml_backend_cpu_buffer_type(), 4096 + 2*ids_need);
            GGML_ASSERT(st.ovl_host != nullptr);
            memset(ggml_backend_buffer_get_base(st.ovl_host), 0, 4096);
            st.ovl_host_slot = ids_need;
        }
        if (ids_chunk != nullptr) {
            if (st.ovl_k > 1) {
                ggml_backend_event_synchronize(st.ovl_up[ok]);           // the slot's previous upload (two ranges back) is done
            }
            char * h = (char *) ggml_backend_buffer_get_base(st.ovl_host) + 4096 + ok*st.ovl_host_slot;
            memcpy(h, st.ids_chunk.data(), ggml_nbytes(ids_chunk));
            st.copy_ptr(st.ovl_be, ids_chunk->data, h, ggml_nbytes(ids_chunk));
        }
    }
    const int64_t t_copy0 = ggml_time_us();
    // dst bytes [off, off + n) from p (host or device memory), on the stream the copies go on
    // LLAMA_MOE_OVL_NOCOPY=1 (debug, wrong output): skip the expert copies, to time the rest
    static const bool ovl_nocopy = getenv("LLAMA_MOE_OVL_NOCOPY") && atoi(getenv("LLAMA_MOE_OVL_NOCOPY")) != 0;
    auto put_any = [&](size_t off, const void * p, size_t n) {
        if (ovl && ovl_nocopy) {
            return;
        }
        if (ovl) {
            st.copy_ptr(st.ovl_be, ovl_dst + off, p, n);
        } else {
            ggml_backend_tensor_set_async(backend, dst, p, off, n);
        }
    };

    // one gather kernel for the range's copies (LLAMA_MOE_GATHER=1, opt-in; default one copy per run): the cached experts
    // from VRAM and the uploads from pinned host memory the GPU reads in place (the arena, LLAMA_MOE_PIN_EXPS); host memory it
    // cannot read (a file mapping) and the pads keep their own copies
    using gather_t  = bool (*)(ggml_backend_t, int, void * const *, const void * const *, const size_t *);
    using hostdev_t = void * (*)(const void *);
    static gather_t  gather_fn  = nullptr;
    static hostdev_t hostdev_fn = nullptr;
    static bool gather_init = false;
    if (!gather_init) {
        gather_init = true;
        // opt-in: SM loads over PCIe were slower than the copy engines (pcbox1 5090, Maya-XS DS4.1 16k prompt: 18.6-19.2 s
        // against 16.0-16.6 s with the per-run copies)
        if (getenv("LLAMA_MOE_GATHER") && atoi(getenv("LLAMA_MOE_GATHER")) != 0) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            gather_fn  = reg ? (gather_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gather_copy") : nullptr;
            hostdev_fn = reg ? (hostdev_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_ptr_device") : nullptr;
            if (!gather_fn || !hostdev_fn) {
                gather_fn = nullptr;
            }
        }
    }
    const bool gather = !ovl && gather_fn != nullptr && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    st.g_dst.clear();
    st.g_src.clear();
    st.g_size.clear();
    // the device address of host memory p (inside host tensor w if w != nullptr), nullptr: the GPU cannot read it in place
    auto host_dev = [&](const void * p, const ggml_tensor * hw) -> const void * {
        intptr_t delta = INTPTR_MIN;
        if (hw != nullptr) {
            auto it = st.host_dev.find(hw->data);
            if (it == st.host_dev.end()) {
                void * d = hostdev_fn(hw->data);
                it = st.host_dev.emplace(hw->data, d ? (intptr_t) d - (intptr_t) hw->data : INTPTR_MIN).first;
            }
            delta = it->second;
        } else {
            const uintptr_t k = (uintptr_t) p >> 30;
            auto it = st.host_dev_gb.find(k);
            if (it == st.host_dev_gb.end()) {
                void * d = hostdev_fn(p);
                it = st.host_dev_gb.emplace(k, d ? (intptr_t) d - (intptr_t) p : INTPTR_MIN).first;
            }
            delta = it->second;
        }
        return delta == INTPTR_MIN ? nullptr : (const void *) ((intptr_t) p + delta);
    };
    // dst bytes [off, off + n) from host memory p (of host tensor hw, or the arena if nullptr)
    auto put_host = [&](size_t off, const void * p, size_t n, const ggml_tensor * hw) {
        const void * d = gather ? host_dev(p, hw) : nullptr;
        if (d != nullptr) {
            st.g_dst.push_back((char *) dst->data + off);
            st.g_src.push_back(d);
            st.g_size.push_back(n);
        } else {
            put_any(off, p, n);
        }
    };

    // group consecutive experts and copy them together
    for (int64_t first = e0; first < e1; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < e1 && st.used[last + 1]) {
            last++;
        }

        // experts [a, b) uploaded from host memory: the ones in the MoE cache's arena (store mode) from there, one by one, the
        // others from the mapping in runs; pad bytes extra after the last one (the arena reads 512 past each expert)
        auto upload = [&](int64_t a, int64_t b, size_t pad) {
            int64_t run = a;
            for (int64_t e = a; e < b && lctx->mc; ++e) {
                const uint8_t * p = lctx->mc->arena_expert(w, e);
                if (p == nullptr) {
                    continue;
                }
                if (run < e) {
                    put_host((run - e0)*expert_size, (const uint8_t *) src->data + (run - e0)*expert_size, (e - run)*expert_size, src);
                }
                put_host((e - e0)*expert_size, p, expert_size + (e + 1 == b ? pad : 0), nullptr);
                run = e + 1;
            }
            // the pad alone when the last expert came from the arena with its pad, or from the device (as before)
            const size_t size = (b - run)*expert_size + (run < b || b == a || lctx->mc->arena_expert(w, b - 1) == nullptr ? pad : 0);
            if (size > 0 && run == b) {
                // only the pad (the bytes after an expert copied from VRAM or the arena): zeros, not the mapping, which store
                // mode drops: each such pad was a page fault read from the SSD (pcbox1 32 GB + 5090: ~10 s per prompt)
                static const uint8_t zeros[4096] = {};
                GGML_ASSERT(size <= sizeof(zeros));
                put_any((run - e0)*expert_size, ovl ? (const uint8_t *) ggml_backend_buffer_get_base(st.ovl_host) : zeros, size);
            } else if (size > 0) {
                put_host((run - e0)*expert_size, (const uint8_t *) src->data + (run - e0)*expert_size, size, src);
            }
        };

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->mc; ) {
            const void * cs = nullptr;
            const int64_t n = lctx->mc->copy_experts(backend, w, dst, e, last, e0, gather || ovl ? &cs : nullptr);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                upload(next, e, 0);
            }
            if (cs != nullptr && ovl) {
                if (!ovl_nocopy) {
                    st.copy_ptr(st.ovl_be, ovl_dst + (e - e0)*expert_size, cs, (size_t) n*expert_size);
                }
            } else if (cs != nullptr) {
                st.g_dst.push_back((char *) dst->data + (e - e0)*expert_size);
                st.g_src.push_back(cs);
                st.g_size.push_back((size_t) n*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t padding = last < e1 - 1 ? std::min<size_t>(expert_size, 512) : 0;
        if (last + 1 - next > 0 || padding > 0) {
            upload(next, last + 1, padding);
        }

        first = last + 1;
    }
    for (size_t i = 0; i < st.g_dst.size(); i += 8192) {
        const int n = (int) std::min<size_t>(8192, st.g_dst.size() - i);
        GGML_ASSERT(gather_fn(backend, n, st.g_dst.data() + i, st.g_src.data() + i, st.g_size.data() + i));
    }
    if (ovl) {
        // the split reads the staging buffer: the weight copy points there (the scheduler sets it again at the next
        // allocation); the compute stream waits for the copies before the split
        dst->data = ovl_dst;
        ggml_backend_event_record(st.ovl_up[ok], st.ovl_be);
        ggml_backend_event_wait(backend, st.ovl_up[ok]);
        st.ovl_k++;
        st.n_ovl++;
        st.ovl_t_copy += ggml_time_us() - t_copy0;
        st.ovl_t_cb   += ggml_time_us() - t_cb0;
    }

    return true;
}

// layer streaming: every expert of stream layer li into staging buffer b, on the copy stream (the caller orders it): the ones in
// the MoE cache from VRAM, the others from host memory (the arena in store mode, else the experts' mapping or pinned copy)
void llama_context::stream_upload(ggml_backend_t backend, int32_t li, int b) {
    auto & st = copy_experts;
    static const bool nocopy = getenv("LLAMA_MOE_OVL_NOCOPY") && atoi(getenv("LLAMA_MOE_OVL_NOCOPY")) != 0;
    static const bool noh2d  = getenv("LLAMA_MOE_STREAM_NOH2D") && atoi(getenv("LLAMA_MOE_STREAM_NOH2D")) != 0;   // debug
    if (nocopy) {
        return;
    }
    if (st.s_read && !stream_layers[li].tensors.empty()) {
        // the arena's cold slots this read reuses may hold the layer two back (this buffer's previous upload): its copies first
        ggml_backend_event_synchronize(st.ovl_up[b]);
        st.s_read_us += (double) mc->stream_prefetch(stream_layers[li].tensors[0].first);
    }
    const int64_t t0 = ggml_time_us();
    struct tmr { copy_experts_info & st; int64_t t0; ~tmr() { st.ovl_t_copy += ggml_time_us() - t0; } } tm_{ st, t0 };
    char * base = (char *) ggml_backend_buffer_get_base(st.ovl_buf[b]);
    st.b_dst.clear(); st.b_src.clear(); st.b_size.clear();
    // LLAMA_MOE_STREAM_BOUNCE_MIB (default 256; 0: off): the experts read from the mapping (the arena could not place them)
    // go SSD -> pinned bounce ring (O_DIRECT, large reads, several threads) -> staging instead of page faults during the H2D
#if defined(_WIN32)
    static const int bnc_mib = 0;   // pread: POSIX only
#else
    static const int bnc_mib = getenv("LLAMA_MOE_STREAM_BOUNCE_MIB") ? atoi(getenv("LLAMA_MOE_STREAM_BOUNCE_MIB")) : 256;
#endif
    struct bjob { char * dst; const ggml_tensor * t; int64_t e; int64_t n; };
    std::vector<bjob> bjobs;
    auto put = [&](void * d, const void * s_, size_t n) {
        if (st.copy_batch) {
            st.b_dst.push_back(d); st.b_src.push_back(s_); st.b_size.push_back(n);
        } else {
            st.copy_ptr(st.ovl_be, d, s_, n);
        }
    };
    for (const auto & t_off : stream_layers[li].tensors) {
        // (no structured bindings: the lambda below captures t, which C++17 / MSVC does not allow for bindings)
        const ggml_tensor * const t = t_off.first;
        const auto          off = t_off.second;
        const int64_t ne = t->ne[2];
        const size_t  es = t->nb[2];
        char * d = base + off;
        int64_t run = 0;   // first expert of the pending run from the mapping
        auto flush = [&](int64_t end) {
            if (end > run && !noh2d) {
                int fd; uint64_t a0; size_t len, skip;
                if (st.s_map || st.s_file || (st.s_read && bnc_mib > 0 && mc->stream_file_range(t, run, 1, fd, a0, len, skip))) {
                    bjobs.push_back({ d + run*es, t, run, end - run });
                } else {
                    put(d + run*es, (const char *) t->data + run*es, (end - run)*es);
                }
            }
        };
        for (int64_t e = 0; e < ne; ) {
            const void * cs = nullptr;
            const int64_t n = mc->copy_experts(backend, t, nullptr, e, ne - 1, 0, &cs);
            if (n > 0 && cs != nullptr) {
                flush(e);
                put(d + e*es, cs, (size_t) n*es);
                e += n;
                run = e;
                continue;
            }
            const uint8_t * p = mc->arena_expert(t, e);
            if (p != nullptr) {
                flush(e);
                if (!noh2d) {
                    put(d + e*es, p, es);
                }
                run = e + 1;
            }
            e++;
        }
        flush(ne);
        st.stream_bytes += (size_t) ne*es;
    }
    if (st.copy_batch) {
        st.copy_batch(st.ovl_be, st.b_dst.size(), st.b_dst.data(), st.b_src.data(), st.b_size.data());
    }
    if (!bjobs.empty()) {
        stream_bounce(bjobs.size(), [&](size_t i, const ggml_tensor *& t, int64_t & e, int64_t & n, char *& dst) {
            t = bjobs[i].t; e = bjobs[i].e; n = bjobs[i].n; dst = bjobs[i].dst;
        }, (size_t) (st.s_map || st.s_file ? 128 : bnc_mib) << 20);
    }
}

// the bounce path of stream_upload: pieces of whole experts, each half of the ring filled by parallel O_DIRECT preads, then its
// H2D copies on the copy stream and an event; a half is refilled after its event
void llama_context::stream_bounce(size_t n_jobs, const std::function<void(size_t, const ggml_tensor *&, int64_t &, int64_t &, char *&)> & job,
        size_t ring_bytes) {
    auto & st = copy_experts;
    const int64_t t0 = ggml_time_us();
    const size_t half = std::max<size_t>(ring_bytes/2, 64u << 20);
    if (st.bnc_buf == nullptr || st.bnc_half != half) {
        st.bnc_free();
        ggml_backend_dev_t dev = ggml_backend_get_device(st.ovl_be);
        ggml_backend_buffer_type_t hb = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        st.bnc_buf = hb ? ggml_backend_buft_alloc_buffer(hb, 2*half + 4096) : nullptr;
        GGML_ASSERT(st.bnc_buf != nullptr && "MoE layer streaming: bounce ring");
        st.bnc_half = half;
        for (int h = 0; h < 2; ++h) {
            st.bnc_ev[h] = ggml_backend_event_new(dev);
            st.bnc_rec[h] = false;
        }
    }
    uint8_t * ring = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(st.bnc_buf), 4096);

    struct piece { int fd; uint64_t a0; size_t len; size_t skip; size_t bytes; char * dst; size_t off; };   // fd -1: a0 is a host address (s_map)
    std::vector<piece> fill;
    size_t used = 0;
    int h = 0;
    const auto run_fill = [&]() {
        if (fill.empty()) {
            return;
        }
        // the reads: up to 8 threads over the pieces
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        const auto rd = [&]() {
            for (size_t i; (i = next.fetch_add(1)) < fill.size(); ) {
                const piece & p = fill[i];
                if (p.fd < 0) {
                    memcpy(ring + (size_t) h*half + p.off, (const void *) (uintptr_t) p.a0, p.len);
                    continue;
                }
                size_t got = 0;
                if (st.s_file) {
                    got = st.s_reader->read(p.fd, p.a0, p.len, ring + (size_t) h*half + p.off);
                }
#if !defined(_WIN32)
                else
                while (got < p.len) {
                    const ssize_t r = pread(p.fd, ring + (size_t) h*half + p.off + got, p.len - got, (off_t) (p.a0 + got));
                    if (r <= 0) {
                        break;
                    }
                    got += (size_t) r;
                }
#endif
                if (got < p.skip + p.bytes) {
                    bad = true;
                }
            }
        };
        std::vector<std::thread> th;
        const size_t nt = std::min<size_t>(8, fill.size());
        for (size_t i = 1; i < nt; ++i) {
            th.emplace_back(rd);
        }
        rd();
        for (auto & x : th) {
            x.join();
        }
        GGML_ASSERT(!bad && "MoE layer streaming: bounce read failed");
        for (const piece & p : fill) {
            st.copy_ptr(st.ovl_be, p.dst, ring + (size_t) h*half + p.off + p.skip, p.bytes);
            st.bnc_bytes += p.bytes;
        }
        ggml_backend_event_record(st.bnc_ev[h], st.ovl_be);
        st.bnc_rec[h] = true;
        fill.clear();
        used = 0;
        h ^= 1;
        if (st.bnc_rec[h]) {
            ggml_backend_event_synchronize(st.bnc_ev[h]);   // that half's copies are done: refill it
            st.bnc_rec[h] = false;
        }
    };
    if (st.bnc_rec[h]) {
        ggml_backend_event_synchronize(st.bnc_ev[h]);
        st.bnc_rec[h] = false;
    }
    for (size_t j = 0; j < n_jobs; ++j) {
        const ggml_tensor * t; int64_t e, n; char * dst;
        job(j, t, e, n, dst);
        const size_t es = t->nb[2];
        // pieces of as many whole experts as fit a half (at least one)
        const int64_t per = std::max<int64_t>(1, (int64_t) ((st.s_map || st.s_file ? std::min<size_t>(half, 4u << 20) : half - 2*4096)/es));
        for (int64_t k = 0; k < n; ) {
            int64_t m = std::min(per, n - k);
            int fd; uint64_t a0; size_t len, skip;
            if (st.s_map) {
                fd = -1; a0 = (uint64_t) (uintptr_t) ((const char *) t->data + (e + k)*es); len = (size_t) m*es; skip = 0;
            } else if (st.s_file) {
                uint64_t o;
                GGML_ASSERT(st.s_reader->find((const char *) t->data + (e + k)*es, (size_t) m*es, fd, o) && "MoE layer streaming: file range");
                a0   = o & ~(uint64_t) (llama_mapped_reader::align - 1);
                skip = (size_t) (o - a0);
                len  = GGML_PAD(skip + (size_t) m*es, llama_mapped_reader::align);
            } else {
                GGML_ASSERT(mc->stream_file_range(t, e + k, m, fd, a0, len, skip));
            }
            GGML_ASSERT(len <= half && "MoE layer streaming: an expert larger than the bounce half");
            if (used + len > half) {
                run_fill();
            }
            fill.push_back({ fd, a0, len, skip, (size_t) m*es, dst + k*es, used });
            used += GGML_PAD(len, 4096);
            k += m;
        }
    }
    run_fill();
    st.bnc_us += (double) (ggml_time_us() - t0);
}

// layer streaming: the staging buffers, allocated in the lent memory at a prompt's first use
void llama_context::stream_staging(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    auto & st = copy_experts;
    if (st.ovl_size < stream_bytes || (moe_chunks->used_now && st.ovl_buf[1] == nullptr)) {
        if (st.s_thread.joinable()) {
            st.s_wait_all();
        }
        ggml_backend_synchronize(backend);
        ggml_backend_synchronize(st.ovl_be);
        st.ovl_free();
        for (int i = 0; i < (moe_chunks->used_now ? 2 : st.n_sbuf); ++i) {
            auto & b = st.ovl_buf[i];
            b = ggml_backend_buft_alloc_buffer(buft, stream_bytes);
            GGML_ASSERT(b != nullptr && "MoE layer streaming: staging buffer");
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_COMPUTE);   // MMQ clears the padding past a weight there
            ggml_backend_buffer_clear(b, 0);   // the MMQ row padding past each tensor reads zeros
        }
        st.ovl_size = stream_bytes;
    }
}

// see ggml_backend_sched_set_placed_copy_callback: a streamed layer's expert weights are used where stream_upload puts them (stream_copy sets the
// address of each), so the graph reserves no copies for them, and the layer's gate, up and down multiplications stay in one split: gate and up
// can run as one kernel, their sort by expert serves down too. LLAMA_MOE_STREAM_PLACED=0: off
bool llama_context::sched_placed_experts(const ggml_tensor * node, const ggml_tensor * src, int64_t * group, ggml_backend_buffer_t * buffer, void ** data, void * user_data) {
    static const bool on = !getenv("LLAMA_MOE_STREAM_PLACED") || atoi(getenv("LLAMA_MOE_STREAM_PLACED")) != 0;
    auto * lctx = (llama_context *) user_data;
    auto & st = lctx->copy_experts;
    if (!on || node->op != GGML_OP_MUL_MAT_ID || node->src[0] != src || node->src[2] == nullptr || lctx->model.arch == LLM_ARCH_INKLING2_LOOP ||
            lctx->stream_bytes == 0 || st.ovl_be == nullptr || !lctx->mc || lctx->mc->flex_in() || node->src[2]->ne[1] <= lctx->moe_chunks->max_tokens) {
        return false;
    }
    const auto it = lctx->stream_map.find(src);
    if (it == lctx->stream_map.end()) {
        return false;
    }
    ggml_backend_t be = nullptr;
    for (auto * b : lctx->backend_ptrs) {
        if (ggml_backend_get_device(b) == ggml_backend_get_device(st.ovl_be)) {
            be = b;
        }
    }
    if (be == nullptr) {
        return false;
    }
    lctx->stream_staging(be, ggml_backend_get_default_buffer_type(be));
    *group  = it->second.first;
    *buffer = st.ovl_buf[it->second.first % (lctx->moe_chunks->used_now ? 2 : st.n_sbuf)];
    *data   = (char *) ggml_backend_buffer_get_base(*buffer) + it->second.second;
    return true;
}

// layer streaming's worker thread, started at its first use
void llama_context::stream_worker(ggml_backend_t backend) {
    auto & st = copy_experts;
    if (!st.s_thread.joinable()) {
        st.s_work = [this, backend](int32_t l, int b) {
            static const bool tr = getenv("LLAMA_LM_TRACE") && atoi(getenv("LLAMA_LM_TRACE")) != 0;
            if (l < 0) {
                // stream_copy_used: the experts guessed for layer -l - 1 (u_ahead; the main thread waits before it changes the list)
                stream_put_used(backend, -l - 1, b, copy_experts.u_ahead, copy_experts.u_have[b]);
                return;
            }
            if (b < 0) {
                // read-only job (one staging buffer): layer l's missing experts into the arena once buffer -b-1's upload (the
                // layer before) is done, so the reads overlap that layer's compute; its upload job then finds them there
                const int64_t t0 = ggml_time_us();
                ggml_backend_event_synchronize(copy_experts.ovl_up[-b - 1]);
                const int64_t t1 = ggml_time_us();
                copy_experts.s_read_us += (double) mc->stream_prefetch(stream_layers[l].tensors[0].first, /*fresh =*/ true);
                if (tr) {
                    LLAMA_LOG_WARN("lm-trace read  l=%2d start %.3f upload-wait %.1f ms read %.1f ms\n", l, t0/1e6, (t1 - t0)/1e3, (ggml_time_us() - t1)/1e3);
                }
                return;
            }
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_wait(copy_experts.ovl_be, copy_experts.ovl_rec[b]);
            stream_upload(backend, l, b);
            ggml_backend_event_record(copy_experts.ovl_up[b], copy_experts.ovl_be);
            if (tr) {
                LLAMA_LOG_WARN("lm-trace upl   l=%2d start %.3f issue %.1f ms\n", l, t0/1e6, (ggml_time_us() - t0)/1e3);
            }
        };
        st.s_start();
    }
}

// LLAMA_MOE_STREAM_USED=N (0: off): batches of 513 (LLAMA_MOE_STREAM_USED_MIN + 1) to N tokens stage only the experts they use, not whole layers.
// Needs both staging buffers and the experts in RAM; not in layer-major windows (several batches read one staged layer)
bool llama_context::stream_used_on(int64_t n_tokens) const {
    const int64_t n_max = stream_used_max();
    static const int64_t n_min = getenv("LLAMA_MOE_STREAM_USED_MIN") ? atoll(getenv("LLAMA_MOE_STREAM_USED_MIN")) : 512;
    const auto & st = copy_experts;
    return n_tokens <= n_max && n_tokens > std::max<int64_t>(n_min, flex_ub) && stream_bytes > 0 && mc && moe_chunks && flex_ub > 0 && !mc->flex_in() &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && st.ovl_be != nullptr && lend_ub > 0 && n_tokens <= lend_ub && !st.s_keep && !st.s_read && !st.s_map && !st.s_file;
}

// the listed experts of stream layer li into staging buffer b on the copy stream, then the buffer's event (the ones in the expert cache: only
// the zeros behind them, stream_gather_used copies those); have: the experts that are
// in the buffer or on their way, the listed ones included
void llama_context::stream_put_used(ggml_backend_t backend, int32_t li, int b, const std::vector<int32_t> & list, const std::vector<uint8_t> & have) {
    auto & st = copy_experts;
    char * base = (char *) ggml_backend_buffer_get_base(st.ovl_buf[b]);
    const uint8_t * zeros = (const uint8_t *) ggml_backend_buffer_get_base(st.ovl_host);
    st.b_dst.clear(); st.b_src.clear(); st.b_size.clear();
    const auto put = [&](void * d, const void * s, size_t n) {
        st.b_dst.push_back(d); st.b_src.push_back(s); st.b_size.push_back(n);
    };
    std::vector<const uint8_t *> src;
    std::vector<uint8_t> dev;
    for (const auto & t_off : stream_layers[li].tensors) {
        const ggml_tensor * t = t_off.first;
        const size_t  es = t->nb[2];
        const int64_t ne = t->ne[2];
        char * d = base + t_off.second;
        mc->expert_sources(backend, t, src, dev);
        for (size_t i = 0; i < list.size(); ) {
            const int32_t e0 = list[i];
            int32_t e = e0;
            // list is in expert order: runs that are contiguous at the source go in one copy
            while (++i < list.size() && list[i] == e + 1 && dev[e + 1] == dev[e] && src[e + 1] == src[e] + es) {
                e++;
            }
            if (!dev[e0]) {
                put(d + e0*es, src[e0], (size_t) (e + 1 - e0)*es);
            }
            if (e + 1 < ne && !have[e + 1]) {
                // MMQ reads a little past an expert: zeros, not what an earlier layer left there
                put(d + (e + 1)*es, zeros, std::min<size_t>(es, 512));
            }
        }
    }
    if (!st.b_dst.empty()) {
        if (st.copy_batch) {
            st.copy_batch(st.ovl_be, st.b_dst.size(), st.b_dst.data(), st.b_src.data(), st.b_size.data());
        } else {
            for (size_t i = 0; i < st.b_dst.size(); ++i) {
                st.copy_ptr(st.ovl_be, st.b_dst[i], st.b_src[i], st.b_size[i]);
            }
        }
    }
    ggml_backend_event_record(st.ovl_up[b], st.ovl_be);
}

// the listed experts that the expert cache holds, from there into staging buffer b, by a kernel on the compute stream. On the copy stream such
// copies ran at ~64 GB/s and held back the uploads queued behind them (5070 Ti, 952 tokens: 8.6 GB, 135 ms)
void llama_context::stream_gather_used(ggml_backend_t backend, int32_t li, int b, const std::vector<int32_t> & list) {
    auto & st = copy_experts;
    if (list.empty()) {
        return;
    }
    char * base = (char *) ggml_backend_buffer_get_base(st.ovl_buf[b]);
    st.g_dst.clear(); st.g_src.clear(); st.g_size.clear();
    std::vector<const uint8_t *> src;
    std::vector<uint8_t> dev;
    for (const auto & t_off : stream_layers[li].tensors) {
        const ggml_tensor * t = t_off.first;
        const size_t es = t->nb[2];
        mc->expert_sources(backend, t, src, dev);
        for (const int32_t e : list) {
            GGML_ASSERT(dev[e]);
            st.g_dst.push_back(base + t_off.second + e*es);
            st.g_src.push_back(src[e]);
            st.g_size.push_back(es);
        }
    }
    using gather_t = bool (*)(ggml_backend_t, int, void * const *, const void * const *, const size_t *);
    static const gather_t gather = [&]() -> gather_t {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        return (gather_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gather_copy");
    }();
    if (gather == nullptr || !gather(backend, (int) st.g_dst.size(), st.g_dst.data(), st.g_src.data(), st.g_size.data())) {
        for (size_t i = 0; i < st.g_dst.size(); ++i) {
            st.copy_ptr(backend, st.g_dst[i], st.g_src[i], st.g_size[i]);
        }
    }
}

// layer streaming, a batch that uses part of a layer's experts: at the layer's first tensor the host reads the layer's routing and the
// guess of the next layer's (one wait: everything before the experts is done, so the other buffer's layer is too), hands the CPU its share, copies the
// used experts that were not copied ahead, and lets the worker copy the guessed experts of the next layer while this one computes.
// A wrong guess costs a copy, never the result. Idea from Basalt (prefill/ahead.cpp)
bool llama_context::stream_copy_used(ggml_backend_t backend, int32_t li, size_t off, ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * w) {
    auto & st = copy_experts;
    const int b = li & 1;
    if (li != st.s_cur) {
        stream_staging(backend, ggml_backend_buffer_get_type(dst->buffer));
        stream_worker(backend);
        if (st.ovl_host == nullptr) {
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            st.ovl_host = ggml_backend_buft_alloc_buffer(hbt ? hbt : ggml_backend_cpu_buffer_type(), 4096);
            GGML_ASSERT(st.ovl_host != nullptr);
            memset(ggml_backend_buffer_get_base(st.ovl_host), 0, 4096);
        }
        const int64_t n_expert = w->ne[2];
        const int64_t t0 = ggml_time_us();
        const ggml_tensor * pred = li + 1 < (int32_t) stream_layers.size() ? mc->prefill_pred(w) : nullptr;
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        if (pred != nullptr) {
            st.u_pred.resize(ggml_nelements(pred));
            ggml_backend_tensor_get_async(backend, pred, st.u_pred.data(), 0, ggml_nbytes(pred));
        }
        mc->prefill_read(backend, w, false);
        ggml_backend_synchronize(backend);
        mc->prefill_read(backend, w, true);   // on a stream of its own: only the CPU's job waits for the expert input
        st.s_wait_all();   // the copies ahead for this layer are queued, their event recorded
        const int64_t t1 = ggml_time_us();
        using done_t = bool (*)(ggml_backend_event_t);
        static const done_t done = [&]() -> done_t {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            return (done_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_done");
        }();
        const bool busy = st.s_have == li && done != nullptr && !done(st.ovl_up[b]);
        st.u_n_busy += busy;

        if (st.u_layer[b] != li) {
            st.u_layer[b] = li;
            st.u_have[b].assign(n_expert, 0);
        }
        auto & have = st.u_have[b];
        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }
        std::vector<const uint8_t *> src;
        std::vector<uint8_t> dev;
        mc->expert_sources(backend, w, src, dev);
        for (int64_t e = 0; e < n_expert; ++e) {
            st.u_n_used      += st.used[e] && !dev[e];
            st.u_n_ahead_hit += st.used[e] && !dev[e] && have[e];
        }
        mc->prefill_plan(backend, w, ids, st.ids_data, st.used, &have, busy);
        std::vector<int32_t> late, cached;
        for (int32_t e = 0; e < n_expert; ++e) {
            if (st.used[e] && !have[e]) {
                late.push_back(e);
                if (dev[e]) {
                    cached.push_back(e);
                }
                have[e] = 1;
                st.u_n_late += !dev[e];
            }
        }
        if (!late.empty() || st.s_have < li) {
            stream_put_used(backend, li, b, late, have);
        }
        ggml_backend_event_wait(backend, st.ovl_up[b]);
        stream_gather_used(backend, li, b, cached);

        static const bool ahead = !getenv("LLAMA_MOE_AHEAD") || atoi(getenv("LLAMA_MOE_AHEAD")) != 0;
        static const int  ahead_min = getenv("LLAMA_MOE_AHEAD_MIN") ? atoi(getenv("LLAMA_MOE_AHEAD_MIN")) : 0;   // test switch: only experts with more rows
        if (pred != nullptr && ahead) {
            const ggml_tensor * wn = stream_layers[li + 1].tensors[0].first;
            const int64_t nn = wn->ne[2];
            st.u_rows.assign(nn, 0);
            for (const int32_t e : st.u_pred) {
                if (e >= 0 && e < nn) {
                    st.u_rows[e]++;
                }
            }
            mc->expert_sources(backend, wn, src, dev);
            // what the CPU will take is not copied: its share of the missed experts, the ones with the fewest rows
            double share = 0.0;
            const int32_t rmax = mc->prefill_max_rows(&share);
            std::vector<std::pair<int32_t, int32_t>> miss;
            for (int32_t e = 0; e < nn; ++e) {
                if (st.u_rows[e] > 0 && !dev[e]) {
                    miss.push_back({ st.u_rows[e], e });
                }
            }
            std::sort(miss.begin(), miss.end());
            const size_t n_cpu = rmax > 0 ? (size_t) (share*miss.size()) : 0;
            for (size_t i = 0; i < n_cpu && miss[i].first <= rmax; ++i) {
                st.u_rows[miss[i].second] = 0;
            }
            const int bn = b ^ 1;
            st.u_layer[bn] = li + 1;
            st.u_have[bn].assign(nn, 0);
            st.u_ahead.clear();
            for (int32_t e = 0; e < nn; ++e) {
                if (!dev[e] && st.u_rows[e] > ahead_min) {
                    st.u_ahead.push_back(e);
                    st.u_have[bn][e] = 1;
                    st.u_n_ahead++;
                }
            }
            st.s_push(-(li + 1) - 1, bn);
            st.s_have = li + 1;
        }
        st.s_cur = li;
        st.u_n_layers++;
        st.u_t_sync += t1 - t0;
        st.u_t_plan += ggml_time_us() - t1;
    }
    dst->data = (char *) ggml_backend_buffer_get_base(st.ovl_buf[b]) + off;
    return true;
}

// layer streaming, the copy callback for a whole host expert tensor of stream layer li: at the layer's first tensor, the copy
// stream uploads the next layer into the other staging buffer after the compute queued so far (this layer's attention; the
// layer two back, the buffer's previous user, is done by then), and the compute stream waits for this layer's upload (issued
// one layer ago, or now for the graph's first layer). The tensor's copy points into the staging buffer. No host wait.
bool llama_context::stream_copy(ggml_backend_t backend, int32_t li, size_t off, ggml_tensor * dst) {
    auto & st = copy_experts;
    const int64_t t_cb0 = ggml_time_us();
    struct tmr { copy_experts_info & st; int64_t t0; ~tmr() { st.ovl_t_cb += ggml_time_us() - t0; } } tm_{ st, t_cb0 };
    stream_staging(backend, ggml_backend_buffer_get_type(dst->buffer));
    stream_worker(backend);
    const int nb = st.n_sbuf;
    if (li != st.s_cur) {
        static const bool tr = getenv("LLAMA_LM_TRACE") && atoi(getenv("LLAMA_LM_TRACE")) != 0;
        if (tr) {
            LLAMA_LOG_WARN("lm-trace layer l=%2d start %.3f\n", li, ggml_time_us()/1e6);
        }
        // ovl_rec[b] / ovl_up[b]: the job for buffer b (layer l, b = l % nb). A job's wait was queued before the next job for the
        // same buffer is pushed, as each push below first waits until the worker has issued everything before it. The job for
        // layer l + nb - 1 is pushed at layer l's start: its buffer's previous user, layer l - 1, is queued before ovl_rec
        if (st.s_have < li) {
            // not prefetched (the graph's first streamed layer): now, after everything queued so far
            st.s_wait_all();
            ggml_backend_event_record(st.ovl_rec[li % nb], backend);
            st.s_push(li, li % nb);
            st.s_have = li;
        }
        // this layer's upload issued (its event recorded): the compute stream waits for it
        st.s_wait_all();
        ggml_backend_event_record(st.ovl_rec[(li + nb - 1) % nb], backend);
        for (int32_t l = st.s_have + 1; l <= li + nb - 1 && l < (int32_t) stream_layers.size(); ++l) {
            // the buffer of l (> li) was last used by layer l - nb <= li - 1, queued before the event just recorded; with
            // nb == 2 that is ovl_rec[(li + 1) % 2], as before
            if (l % nb != (li + nb - 1) % nb) {
                ggml_backend_event_record(st.ovl_rec[l % nb], backend);
            }
            st.s_push(l, l % nb);
            st.s_have = l;
        }
        ggml_backend_event_wait(backend, st.ovl_up[li % nb]);
        if (nb == 1 && st.s_read && li + 1 < (int32_t) stream_layers.size()) {
            // one buffer: the next layer's SSD reads start now (behind this layer's upload), the next layer's upload waits for them
            st.s_push(li + 1, -1);
        }
        st.s_cur = li;
        st.n_stream++;
    }
    dst->data = (char *) ggml_backend_buffer_get_base(st.ovl_buf[li % nb]) + off;
    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            ggml_backend_sched_wait_input_copies(sched.get()); // GGML_SCHED_BATCH_INPUTS=2
        res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_margin            =*/ (size_t) 1024*1024*1024,
        /*.moe_cache_margin_draft      =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

bool llama_set_rs_tail(llama_context * ctx, uint32_t n) {
    return ctx->set_rs_tail(n);
}

bool llama_set_rs_write_back(llama_context * ctx, llama_seq_id seq_id, uint32_t n) {
    auto * mem = llama_get_memory(ctx);
    return mem && mem->set_rs_write_back(seq_id, n);
}

void llama_moe_prompt_done(llama_context * ctx) {
    ctx->moe_prompt_done();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

bool llama_context::moe_shadow(bool on) {
    return moe_cache ? moe_cache->set_shadow(on) : false;
}

bool llama_moe_shadow(llama_context * ctx, bool on) {
    return ctx->moe_shadow(on);
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_pool_span(llama_context * ctx, int32_t span) {
    ctx->synchronize();

    return ctx->get_embeddings_span(span);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

int64_t llama_get_embeddings_nextn_gen(llama_context * ctx) {
    return ctx->nextn_alt ? ctx->nextn_gen : -1;
}

void llama_set_embeddings_nextn_run_reader(llama_context * ctx, llama_context * reader) {
    ctx->nextn_run_reader = reader;
}

float * llama_get_embeddings_nextn_lazy(llama_context * ctx, llama_context * reader) {
    return ctx->get_embeddings_nextn_lazy(reader);
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

bool llama_mtp_chain_enabled(const llama_context * ctx) {
    return ctx->mtp_chain_enabled();
}

void llama_mtp_pass_hold(llama_context * ctx, bool hold) {
    ctx->mtp_pass_hold(hold);
}

void llama_mtp_chain_begin(llama_context * ctx, llama_token token, const float * h) {
    ctx->mtp_chain_begin(token, h);
}

void llama_mtp_chain_record(llama_context * ctx, int32_t step) {
    ctx->mtp_chain_record(step);
}

void llama_mtp_chain_end(llama_context * ctx, llama_token * out, int32_t n) {
    ctx->mtp_chain_end(out, n);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
