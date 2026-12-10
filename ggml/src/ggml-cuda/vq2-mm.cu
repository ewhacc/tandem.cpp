// tandem.cpp: VQ2 experts in large batches (MUL_MAT_ID with more tokens than MMVQ takes). No host sync, so the op is
// graph-capturable and honors GGML_MUL_MAT_ID_RANGED_PARAM (ids out of [0, ne02) are skipped, their dst rows are not written).
//   1. mm_ids_helper (MMQ's): the pairs sorted by expert (ids_src1 / ids_dst / expert_bounds); out-of-range ids match no expert
//   2. the sorted activations as f16 rows [n_pairs][K]; per expert its first tile in the launch (one 64-column tile per block)
//   3. per block 64 weight rows x 64 pairs: each 256-column VQ2 block is decoded to f16 in shared memory with its 2-bit steps
//      folded in (codebook value x 2^(-j/2): within f16's normal range), multiplied with mma.sync m16n8k16 (f32 accumulators), and
//      the block's 2^(T/2) is applied per row to its partial sum (as MMQ applies per-block scales). NVIDIA Ampere and newer.
#include "vq2.cuh"
#include "mmid.cuh"

#define VQ2_MM_BM   128
#define VQ2_MM_NT   256          // 8 warps as 4 x 2, each 32 rows x 32 pairs
#define VQ2_MM_BN   64
#define VQ2_MM_BK   128          // half a VQ2 block per shared-memory stage
#define VQ2_MM_LDS  (VQ2_MM_BK + 8)   // padded row (halves): ldmatrix rows hit distinct banks

void ggml_cuda_vq2_upload_mm(const void * h_tab_half) {
    vq2_tab_upload(h_tab_half);
}

bool ggml_cuda_vq2_mm_id_available(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE && cc >= GGML_CUDA_CC_AMPERE;
}

// the pairs' activations in expert order, f32 -> f16 scaled to max |x| = 1 (ysc[k] = the max, applied to the output): the
// f16 accumulation of the kernel then stays far from f16's range (|w| <= 6: a 32-product sum is at most 192), and small
// activations keep f16's full precision
static __global__ void __launch_bounds__(128) vq2_mm_gather_f16(const float * __restrict__ src1, const int32_t * __restrict__ ids_src1,
        const int32_t * __restrict__ expert_bounds, const int n_experts, half * __restrict__ y, float * __restrict__ ysc, const int K,
        const int64_t s11) {
    const int k = blockIdx.x;
    if (k >= expert_bounds[n_experts]) {
        return;
    }
    const float4 * x = (const float4 *) (src1 + (int64_t) ids_src1[k]*s11);
    float m = 0.0f;
    for (int i = threadIdx.x; i < K/4; i += blockDim.x) {
        const float4 v = x[i];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float sm[4];
    m = warp_reduce_max(m);
    if (threadIdx.x % 32 == 0) {
        sm[threadIdx.x / 32] = m;
    }
    __syncthreads();
    m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float is = m > 0.0f && isfinite(m) ? 1.0f/m : 1.0f;
    if (threadIdx.x == 0) {
        ysc[k] = m > 0.0f && isfinite(m) ? m : 1.0f;
    }
    half2 * o = (half2 *) (y + (int64_t) k*K);
    for (int i = threadIdx.x; i < K/4; i += blockDim.x) {
        const float4 v = x[i];
        o[2*i + 0] = __floats2half2_rn(v.x*is, v.y*is);
        o[2*i + 1] = __floats2half2_rn(v.z*is, v.w*is);
    }
}

// tile_start[e] = first tile of expert e (64 pairs per tile), tile_start[n_experts] = the tile count
static __global__ void vq2_mm_tiles(const int32_t * __restrict__ expert_bounds, const int n_experts, int32_t * __restrict__ tile_start) {
    if (threadIdx.x != 0) {
        return;
    }
    int t = 0;
    for (int e = 0; e < n_experts; ++e) {
        tile_start[e] = t;
        t += (expert_bounds[e + 1] - expert_bounds[e] + VQ2_MM_BN - 1)/VQ2_MM_BN;
    }
    tile_start[n_experts] = t;
}

static __device__ __forceinline__ void vq2_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const half * p) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, p);
    NO_DEVICE_CODE;
#endif
}

// f16 accumulation (full rate on GeForce, where f32 accumulation runs at half rate): d += a*b, d as 2 x half2
static __device__ __forceinline__ void vq2_mma_16816_h(uint32_t * d, const uint32_t * a, const uint32_t b0, const uint32_t b1) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void vq2_mma_16816(float * d, const uint32_t * a, const uint32_t b0, const uint32_t b1) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    GGML_UNUSED_VARS(d, a, b0, b1);
    NO_DEVICE_CODE;
#endif
}

// VQ2_MM_NT threads: warps of 32 rows x 32 pairs (2 m16 x 4 n8 tiles), VQ2_MM_BM/32 x 2 of them
static __global__ void __launch_bounds__(VQ2_MM_NT) vq2_mm_id_kernel(
        const char * __restrict__ x, const half * __restrict__ y, const float * __restrict__ ysc, float * __restrict__ dst,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_bounds, const int32_t * __restrict__ tile_start,
        const int n_experts, const int N, const int K, const int64_t nb01, const int64_t nb02, const int64_t s1) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    extern __shared__ __align__(16) char vq2_mm_smem[];
    half  * As = (half *) vq2_mm_smem;
    half  * Bs = As + VQ2_MM_BM*VQ2_MM_LDS;
    float * Ts = (float *) (Bs + VQ2_MM_BN*VQ2_MM_LDS);

    // one flat grid, the row block fastest: the blocks of an activation tile run together and read it from L2 (the f16
    // activations of a 4096-token batch, 252 MB at K = 5120, would else stream from DRAM once per row block)
    const int nrb  = (N + VQ2_MM_BM - 1)/VQ2_MM_BM;
    const int tile = blockIdx.x / nrb;
    if (tile >= tile_start[n_experts]) {
        return;
    }
    int lo = 0, hi = n_experts - 1;    // the expert e with tile_start[e] <= tile < tile_start[e + 1]
    while (lo < hi) {
        const int mid = (lo + hi + 1)/2;
        if (tile_start[mid] <= tile) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int e  = lo;
    const int c0 = expert_bounds[e] + (tile - tile_start[e])*VQ2_MM_BN;
    const int nc = min(VQ2_MM_BN, expert_bounds[e + 1] - c0);
    const int r0 = (blockIdx.x % nrb)*VQ2_MM_BM;

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int wm   = warp / 2, wn = warp % 2;
    const int g    = lane / 4, t4 = lane % 4;

    float acc[2][4][4];
    float part[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    // the decoding thread's row and code words: row tid/2, 8 code words (64 values) of each 128-value stage
    const int  drow = tid >> 1;
    const int  dsub = tid & 1;
    const bool drow_ok = r0 + drow < N;
    const char * xrow = x + (int64_t) e*nb02 + (int64_t) (r0 + drow)*nb01;
    const half2 steps[4] = { __float2half2_rn(1.0f), __float2half2_rn(0.70710678118654752f), __float2half2_rn(0.5f), __float2half2_rn(0.35355339059327376f) };

    const int nkb = K / QK_K;
    for (int kb = 0; kb < nkb; ++kb) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) part[mi][ni][q] = 0.0f;

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // activations: 64 pairs x 128 halves = 1024 x 16 bytes
#pragma unroll
            for (int i = 0; i < 1024/VQ2_MM_NT; ++i) {
                const int idx = tid + VQ2_MM_NT*i;
                const int col = idx / 16, q = idx % 16;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (col < nc) {
                    v = *(const uint4 *) (y + (int64_t) (c0 + col)*K + kb*QK_K + h*VQ2_MM_BK + q*8);
                }
                *(uint4 *) (Bs + col*VQ2_MM_LDS + q*8) = v;
            }
            // weights: the 8 code words of this thread, decoded (block_vq2 is 68 bytes: 4-byte loads)
            if (drow_ok) {
                const uint32_t * b32 = (const uint32_t *) (xrow + (int64_t) kb*sizeof(block_vq2));
                const uint32_t jt = b32[16];                 // j (16 bits), T (8 bits), pad
                const int      j  = jt & 0xFFFF;
                if (h == 0 && dsub == 0) {
                    Ts[drow] = vq2_scale((int8_t) (jt >> 16));
                }
                const int gw0 = h*16 + dsub*8;               // first code word (of 32 in the block)
#pragma unroll
                for (int w2 = 0; w2 < 4; ++w2) {
                    const uint32_t two = b32[gw0/2 + w2];
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const uint32_t code = s ? two >> 16 : two & 0xFFFF;
                        const int      gw   = gw0 + 2*w2 + s;
                        const uint32_t sg   = vq2_signs(code);
                        uint4 v = vq2_tab[code >> 7];
                        v.x ^= ((sg & 0x01) << 15) | ((sg & 0x02) << 30);
                        v.y ^= ((sg & 0x04) << 13) | ((sg & 0x08) << 28);
                        v.z ^= ((sg & 0x10) << 11) | ((sg & 0x20) << 26);
                        v.w ^= ((sg & 0x40) <<  9) | ((sg & 0x80) << 24);
                        const half2 f = steps[(j >> (2*(gw/4))) & 3];
                        half2 * hv = (half2 *) &v;
                        hv[0] = __hmul2(hv[0], f); hv[1] = __hmul2(hv[1], f); hv[2] = __hmul2(hv[2], f); hv[3] = __hmul2(hv[3], f);
                        *(uint4 *) (As + drow*VQ2_MM_LDS + (dsub*8 + 2*w2 + s)*8) = v;
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    *(uint4 *) (As + drow*VQ2_MM_LDS + (dsub*8 + w)*8) = make_uint4(0, 0, 0, 0);
                }
                if (h == 0 && dsub == 0) {
                    Ts[drow] = 0.0f;
                }
            }
            __syncthreads();

            // two k16 steps (32 products) accumulate in f16, then into the f32 partial sums
#pragma unroll
            for (int ks2 = 0; ks2 < VQ2_MM_BK/32; ++ks2) {
                uint32_t hacc[2][4][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) hacc[mi][ni][0] = hacc[mi][ni][1] = 0u;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int ks = 2*ks2 + kk;
                    uint32_t a[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const half * p = As + (wm*32 + mi*16 + lane % 16)*VQ2_MM_LDS + ks*16 + (lane / 16)*8;
                        vq2_ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], p);
                    }
#pragma unroll
                    for (int np = 0; np < 2; ++np) {   // two n8 tiles per ldmatrix.x4
                        uint32_t b[4];
                        const int mtx = lane / 8;
                        const half * p = Bs + (wn*32 + np*16 + (lane % 8) + 8*(mtx / 2))*VQ2_MM_LDS + ks*16 + 8*(mtx % 2);
                        vq2_ldmatrix_x4(b[0], b[1], b[2], b[3], p);
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            vq2_mma_16816_h(hacc[mi][2*np + 0], a[mi], b[0], b[1]);
                            vq2_mma_16816_h(hacc[mi][2*np + 1], a[mi], b[2], b[3]);
                        }
                    }
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float2 lo = __half22float2(*(const half2 *) &hacc[mi][ni][0]);   // row g
                        const float2 hi = __half22float2(*(const half2 *) &hacc[mi][ni][1]);   // row g + 8
                        part[mi][ni][0] += lo.x; part[mi][ni][1] += lo.y;
                        part[mi][ni][2] += hi.x; part[mi][ni][3] += hi.y;
                    }
            }
            if (h == 1) {
                // the block's 2^(T/2) per row, read before the barrier the next block's decode waits for
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const float sa = Ts[wm*32 + mi*16 + g], sb = Ts[wm*32 + mi*16 + g + 8];
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        acc[mi][ni][0] += part[mi][ni][0]*sa;
                        acc[mi][ni][1] += part[mi][ni][1]*sa;
                        acc[mi][ni][2] += part[mi][ni][2]*sb;
                        acc[mi][ni][3] += part[mi][ni][3]*sb;
                    }
                }
            }
            __syncthreads();
        }
    }

    // D fragment: rows g / g + 8, columns 2 t4 / 2 t4 + 1
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = r0 + wm*32 + mi*16 + g + (q >= 2 ? 8 : 0);
                const int col = wn*32 + ni*8 + 2*t4 + (q & 1);
                if (row < N && col < nc) {
                    dst[(int64_t) ids_dst[c0 + col]*s1 + row] = acc[mi][ni][q]*ysc[c0 + col];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, ysc, dst, ids_dst, expert_bounds, tile_start, n_experts, N, K, nb01, nb02, s1);
    NO_DEVICE_CODE;
#endif
}

// per-expert column bounds of the sorted pairs: bounds[e] = number of pairs with an expert id in [0, e). The ids helper sorts
// the pairs by expert in that order and skips ids outside [0, n_exp), so these are the ranges it wrote (it now returns tile
// specs instead of bounds)
static __global__ void vq2_mm_bounds(const int32_t * __restrict__ ids, int32_t * __restrict__ bounds, const int n_exp,
        const int n_used, const int n_tokens, const int si1) {
    extern __shared__ int vq2_hist[];
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        vq2_hist[e] = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < n_used*n_tokens; p += blockDim.x) {
        const int id = ids[(p / n_used)*si1 + p % n_used];
        if (id >= 0 && id < n_exp) {
            atomicAdd(&vq2_hist[id], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_exp; e++) {
            bounds[e] = acc;
            acc += vq2_hist[e];
        }
        bounds[n_exp] = acc;
    }
}

void ggml_cuda_mul_mat_vq2_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_VQ2 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(src0->ne[0] % QK_K == 0 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % src1->nb[1] == 0);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && dst->nb[2] == dst->ne[1]*dst->nb[1]);
    cudaStream_t stream = ctx.stream();

    const int     K        = (int) src0->ne[0];
    const int     N        = (int) src0->ne[1];
    const int     n_exp    = (int) src0->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_pairs  = n_used*n_tokens;
    GGML_ASSERT(dst->ne[1] == n_used && dst->ne[2] == n_tokens);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), n_exp + 1);
    ggml_cuda_pool_alloc<int32_t> tiles(ctx.pool(), n_exp + 1);
    ggml_cuda_pool_alloc<half>    y16(ctx.pool(), n_pairs*K);
    ggml_cuda_pool_alloc<float>   ysc(ctx.pool(), n_pairs);

    const int si1  = (int) (ids->nb[1]/ggml_element_size(ids));
    const int sis1 = (int) (src1->nb[2]/src1->nb[1]);
    const int ntj = (int) ((n_pairs + VQ2_MM_BN - 1)/VQ2_MM_BN) + n_exp;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        n_exp, (int) n_tokens, (int) n_used, (int) src1->ne[1], VQ2_MM_BN, si1, sis1, /*write_inverse =*/ false, stream);
    vq2_mm_bounds<<<1, 1024, n_exp*sizeof(int), stream>>>((const int32_t *) ids->data, bounds.get(), n_exp, (int) n_used, (int) n_tokens, si1);
    CUDA_CHECK(cudaGetLastError());

    vq2_mm_gather_f16<<<(unsigned) n_pairs, 128, 0, stream>>>((const float *) src1->data, ids_src1.get(), bounds.get(), n_exp,
        y16.get(), ysc.get(), K, (int64_t) (src1->nb[1]/sizeof(float)));
    vq2_mm_tiles<<<1, 32, 0, stream>>>(bounds.get(), n_exp, tiles.get());
    CUDA_CHECK(cudaGetLastError());

    // at most one partial tile per expert beyond the full ones
    const int64_t max_tiles = (n_pairs + VQ2_MM_BN - 1)/VQ2_MM_BN + n_exp;
    const int64_t nrb = (N + VQ2_MM_BM - 1)/VQ2_MM_BM;
    GGML_ASSERT(max_tiles*nrb < INT32_MAX);
    const dim3 grid((unsigned) (max_tiles*nrb), 1, 1);
#if defined(GGML_USE_HIP)
    GGML_ABORT("vq2-mm: NVIDIA only (ggml_cuda_vq2_mm_id_available)");
#else
    const size_t smem = (size_t) (VQ2_MM_BM + VQ2_MM_BN)*VQ2_MM_LDS*sizeof(half) + VQ2_MM_BM*sizeof(float);
    static bool smem_set[GGML_CUDA_MAX_DEVICES] = {};
    if (!smem_set[ctx.device]) {
        CUDA_CHECK(cudaFuncSetAttribute(vq2_mm_id_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        smem_set[ctx.device] = true;
    }
    vq2_mm_id_kernel<<<grid, VQ2_MM_NT, smem, stream>>>((const char *) src0->data, y16.get(), ysc.get(), (float *) dst->data, ids_dst.get(), bounds.get(),
        tiles.get(), n_exp, N, K, (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) (dst->nb[1]/sizeof(float)));
    CUDA_CHECK(cudaGetLastError());
#endif
}
