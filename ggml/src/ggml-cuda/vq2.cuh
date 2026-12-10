#pragma once
// tandem.cpp: VQ2 codebook on the GPU (block_vq2 in ggml-common.h). Each translation unit that decodes VQ2 has its own copy
// of the table (static __device__), uploaded before the first graph that could use it (ggml_cuda_vq2_sync in ggml-cuda.cu,
// outside any CUDA graph capture). Entry i = 8 halves (exact: the codebook is e4m3).
#include "common.cuh"

static __device__ uint4 vq2_tab[512];

static void vq2_tab_upload(const void * h_tab_half) {
#if defined(GGML_USE_HIP)
    CUDA_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(vq2_tab), h_tab_half, sizeof(uint4)*512));
#else
    CUDA_CHECK(cudaMemcpyToSymbol(vq2_tab, h_tab_half, sizeof(uint4)*512));
#endif
}

// the per-TU uploaders (convert.cu, mmvq.cu), called by ggml_cuda_vq2_sync for the current device
void ggml_cuda_vq2_upload_convert(const void * h_tab_half);
void ggml_cuda_vq2_upload_mmvq(const void * h_tab_half);
void ggml_cuda_vq2_upload_mm(const void * h_tab_half);

// large batches of VQ2 experts (vq2-mm.cu): f16 tensor-core tiles, no host sync, honors ranged ids. NVIDIA Ampere and newer.
bool ggml_cuda_vq2_mm_id_available(int cc);
void ggml_cuda_mul_mat_vq2_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst);

// 2^(e/2) for the half-octave exponent e
static __device__ __forceinline__ float vq2_scale(int e) {
    return ldexpf((e & 1) ? 1.41421356237309505f : 1.0f, (e - (e & 1))/2);
}

// the 8 sign bits of a code: 7 stored, the 8th = parity
static __device__ __forceinline__ uint32_t vq2_signs(uint32_t code) {
    const uint32_t s = code & 0x7F;
    return s | ((__popc(s) & 1) << 7);
}
