// hc-basalt.cu (release stub): the development tree's LLAMA_HC_BASALT test port is not part of the release. The op it backs
// (GGML_OP_DSV4_HC_PRE mode 2) is never supported here, so LLAMA_HC_BASALT=1 has no CUDA kernel and must not be set.
#include "common.cuh"

bool ggml_cuda_hc_basalt_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_op_hc_basalt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("LLAMA_HC_BASALT is a development test port, not part of this build");
}
