// octallm CUDA kernels for Qwen4-MoE inference.
//
// Compiled by NVRTC (or pre-compiled to PTX at build time) and loaded through the
// CUDA driver API. Deliberately avoids <cuda_fp16.h>/<cuda_bf16.h> so that NVRTC
// never needs a CUDA toolkit include path: bf16 is handled as raw 16-bit bits.
//
// Layout conventions
// ------------------
// * activations: row-major `(rows, cols)`, bf16 unless noted; `float*` where the
//   reference implementation keeps fp32 (logits, moe routing weights, gates).
// * weights: `[row data][scales]`; int4 rows are packed nibbles (low nibble =
//   even index, value = nibble-8), int8 rows are signed bytes, scales are fp16
//   with `gs` elements per scale.
// * KV pages: `[block][block_size][num_kv_heads][head_dim]` bf16.
// * token metadata: per-token (seq, pos, slot, kv_len), plus per-seq offsets.

typedef unsigned short bf16;
typedef unsigned int u32;

#define MAX_SEQ_TILE 8
#define KCHUNK 512

__device__ __forceinline__ float b2f(bf16 v) { return __uint_as_float((unsigned)v << 16); }
__device__ __forceinline__ bf16 f2b(float v) {
    unsigned u = __float_as_uint(v);
    unsigned r = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (bf16)r;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

// Block-wide sum: warp-reduce, one atomic per warp into a pre-zeroed shared slot.
__device__ __forceinline__ void block_reduce_atomic(float local, float* shared, float* out) {
    local = warp_reduce_sum(local);
    if ((threadIdx.x & 31) == 0) atomicAdd(shared, local);
    __syncthreads();
    *out = *shared;
}


// Quantisation scales are IEEE half (f16) so they keep ~3 decimal digits; they were
// stored with f16::from_f32() and must not be read as bfloat16.
__device__ __forceinline__ float f16_bits_to_f32_dev(unsigned short h) {
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    float v;
    if (exp == 0) {
        v = mant == 0 ? 0.0f : ((float)mant * 5.9604644775390625e-8f);
    } else if (exp == 31) {
        v = mant ? (0.0f / 0.0f) : (1.0f / 0.0f);
    } else {
        v = __uint_as_float((unsigned)((exp - 15 + 127) << 23) | ((unsigned)mant << 13));
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float deq(const unsigned char* row, const bf16* srow, int gs, int idx, int qtype) {
    float s = f16_bits_to_f32_dev(((const unsigned short*)srow)[idx / gs]);
    float v;
    if (qtype == 4) {
        unsigned char byte = row[idx >> 1];
        int n = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
        v = (float)(n - 8);
    } else if (qtype == 8) {
        v = (float)((signed char)row[idx]);
    } else {
        v = 0.0f;
    }
    return v * s;
}

// ===========================================================================
// Element-wise kernels
// ===========================================================================

extern "C" __global__ void k_silu(const bf16* x, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(silu_f(b2f(x[i])));
}
extern "C" __global__ void k_sigmoid(const bf16* x, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(sigmoid_f(b2f(x[i])));
}
extern "C" __global__ void k_mul(const bf16* a, const bf16* b, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(b2f(a[i]) * b2f(b[i]));
}
extern "C" __global__ void k_add(const bf16* a, const bf16* b, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(b2f(a[i]) + b2f(b[i]));
}
extern "C" __global__ void k_add_scaled(bf16* out, const bf16* a, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(b2f(out[i]) + b2f(a[i]) * scale);
}
extern "C" __global__ void k_copy(const bf16* x, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}
extern "C" __global__ void k_silu_mul(const bf16* g, const bf16* u, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(silu_f(b2f(g[i])) * b2f(u[i]));
}
extern "C" __global__ void k_scale_rows(bf16* x, const float* scale, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float s = scale[r];
    bf16* p = x + (size_t)r * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] = f2b(b2f(p[i]) * s);
}
// out[n, inter] = silu(x[n, 2*inter][i]) * x[n, 2*inter][inter+i]
extern "C" __global__ void k_silu_mul_split(const bf16* x, bf16* out, int n, int inter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * inter) return;
    int t = idx / inter;
    int i = idx - t * inter;
    const bf16* row = x + (size_t)t * 2 * inter;
    out[idx] = f2b(silu_f(b2f(row[i])) * b2f(row[inter + i]));
}
extern "C" __global__ void k_f32_to_bf16(const float* x, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(x[i]);
}

// ===========================================================================
// Normalisation
// ===========================================================================

// Grouped RMSNorm. `cols` = hidden width, `group` divides cols. Used for the
// hyper-connection norms (group = hidden_size, 4 streams) and for PLE norms.
extern "C" __global__ void k_rmsnorm_grouped(const bf16* x, const bf16* w, bf16* out,
                                             int n, int cols, int group, float eps, int unit_offset) {
    int t = blockIdx.x;
    if (t >= n) return;
    const bf16* xr = x + (size_t)t * cols;
    bf16* orow = out + (size_t)t * cols;
    int groups = cols / group;
    __shared__ float ssum;
    for (int g = 0; g < groups; g++) {
        const bf16* base = xr + g * group;
        if (threadIdx.x == 0) ssum = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int i = threadIdx.x; i < group; i += blockDim.x) {
            float v = b2f(base[i]);
            local += v * v;
        }
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
        __syncthreads();
        float scale = rsqrtf(ssum / (float)group + eps);
        for (int i = threadIdx.x; i < group; i += blockDim.x) {
            float wv = b2f(w[g * group + i]);
            if (unit_offset) wv += 1.0f;
            orow[g * group + i] = f2b(b2f(base[i]) * scale * wv);
        }
    }
}

// Per-row RMSNorm (rows = n*heads, d = head_dim), unit-offset weight.
extern "C" __global__ void k_rmsnorm_rows(const bf16* x, const bf16* w, bf16* out, int rows, int d, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16* xr = x + (size_t)r * d;
    bf16* orow = out + (size_t)r * d;
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = b2f(xr[i]);
        local += v * v;
    }
    local = warp_reduce_sum(local);
    if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
    __syncthreads();
    float scale = rsqrtf(ssum / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        orow[i] = f2b(b2f(xr[i]) * scale * (b2f(w[i]) + 1.0f));
    }
}

// Gated RMSNorm: norm(x) * w * act(z); act = sigmoid when gate_sigmoid else silu.
extern "C" __global__ void k_rmsnorm_gated(const bf16* x, const bf16* z, const bf16* w, bf16* out,
                                           int rows, int d, float eps, int gate_sigmoid) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16* xr = x + (size_t)r * d;
    const bf16* zr = z + (size_t)r * d;
    bf16* orow = out + (size_t)r * d;
    __shared__ float ssum;
    if (threadIdx.x == 0) ssum = 0.0f;
    __syncthreads();
    float local = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = b2f(xr[i]);
        local += v * v;
    }
    local = warp_reduce_sum(local);
    if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
    __syncthreads();
    float scale = rsqrtf(ssum / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float g = b2f(zr[i]);
        g = gate_sigmoid ? sigmoid_f(g) : silu_f(g);
        orow[i] = f2b(b2f(xr[i]) * scale * b2f(w[i]) * g);
    }
}

// out[n, hc*h][s*h+c] = sigmoid(sign(g)*sqrt(|g|)) * value[n,c]
extern "C" __global__ void k_gate_broadcast_mul(const float* gate, const bf16* value, bf16* out,
                                                int n, int hc, int h) {
    int t = blockIdx.x;
    if (t >= n) return;
    for (int s = 0; s < hc; s++) {
        float g = gate[t * hc + s];
        float a = fabsf(g);
        a = a < 1e-6f ? 1e-6f : a;
        float gg = sqrtf(a) * (g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f));
        float sg = sigmoid_f(gg);
        bf16* dst = out + ((size_t)t * hc + s) * h;
        const bf16* src = value + (size_t)t * h;
        for (int c = threadIdx.x; c < h; c += blockDim.x) dst[c] = f2b(sg * b2f(src[c]));
    }
}

// out[n, hc][t,s] = sum_c a[t, s*h+c] * b[t, s*h+c] / sqrt(h)
extern "C" __global__ void k_gate_dot(const bf16* a, const bf16* b, float* out, int n, int hc, int h) {
    int t = blockIdx.x;
    if (t >= n) return;
    float inv = rsqrtf((float)h);
    // block-wide reduction (blockDim is 256, so a warp reduce alone is not enough)
    __shared__ float ssum;
    for (int s = 0; s < hc; s++) {
        const bf16* pa = a + ((size_t)t * hc + s) * h;
        const bf16* pb = b + ((size_t)t * hc + s) * h;
        if (threadIdx.x == 0) ssum = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) local += b2f(pa[c]) * b2f(pb[c]);
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
        __syncthreads();
        if (threadIdx.x == 0) out[t * hc + s] = ssum * inv;
        __syncthreads();
    }
}

// ===========================================================================
// Gather
// ===========================================================================

// Embedding lookup from a quantized (or bf16) table.
extern "C" __global__ void k_embed_gather(const unsigned char* table, int rows, int cols, int qtype,
                                          int gs, const u32* ids, bf16* out, int n) {
    int t = blockIdx.x;
    if (t >= n) return;
    int row = (int)ids[t];
    bf16* dst = out + (size_t)t * cols;
    if (qtype == 0) {
        const bf16* src = (const bf16*)table + (size_t)row * cols;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = src[c];
        return;
    }
    int row_data = (qtype == 4) ? (cols / 2) : cols;
    int groups = (cols + gs - 1) / gs;
    const unsigned char* rrow = table + (size_t)row * row_data;
    const bf16* srow = (const bf16*)(table + (size_t)rows * row_data) + (size_t)row * groups;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = f2b(deq(rrow, srow, gs, c, qtype));
}

// n-gram gather: out[t, head*hd + c] = table[ids[t, head], c]
extern "C" __global__ void k_ngram_gather(const unsigned char* table, int rows, int hd, int nh, int qtype,
                                          int gs, const u32* ids, bf16* out, int n) {
    int block = blockIdx.x;  // (t, head)
    int t = block / nh;
    int head = block % nh;
    if (t >= n) return;
    int row = (int)ids[t * nh + head];
    int cols = hd;
    bf16* dst = out + ((size_t)t * nh + head) * hd;
    if (qtype == 0) {
        const bf16* src = (const bf16*)table + (size_t)row * cols;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = src[c];
        return;
    }
    int row_data = (qtype == 4) ? (cols / 2) : cols;
    int groups = (cols + gs - 1) / gs;
    const unsigned char* rrow = table + (size_t)row * row_data;
    const bf16* srow = (const bf16*)(table + (size_t)rows * row_data) + (size_t)row * groups;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[c] = f2b(deq(rrow, srow, gs, c, qtype));
    }
}

extern "C" __global__ void k_gather_rows(const bf16* x, const u32* rows, bf16* out, int n_out, int cols) {
    int t = blockIdx.x;
    if (t >= n_out) return;
    int r = (int)rows[t];
    const bf16* src = x + (size_t)r * cols;
    bf16* dst = out + (size_t)t * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = src[c];
}

// ===========================================================================
// Quantized GEMV / GEMM  (the bandwidth-critical path)
// ===========================================================================
//
// Block = 8 warps; warp `w` owns output row `blockIdx.x*8 + w`.
// Tokens are tiled by gridDim.y (8 tokens per block) and cached in shared memory
// in K-chunks, so each block reads the activation tile once and the weight rows
// exactly once from HBM.

template <int QT>
__device__ __forceinline__ float dq_t(const unsigned char* row, const bf16* srow, int gs, int idx) {
    if (QT == 0) {
        return b2f(((const bf16*)row)[idx]);
    }
    if (QT == 1) {
        return __uint_as_float(*(const u32*)(row + (size_t)idx * 4));
    }
    return deq(row, srow, gs, idx, QT);
}

template <int QT, int OUT_F32>
__device__ __forceinline__ void gemv_body(const unsigned char* W, const bf16* x, void* outv,
                                          int rows, int cols, int n, int gs, int row_data, int groups) {
    __shared__ bf16 xs[MAX_SEQ_TILE][KCHUNK];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * MAX_SEQ_TILE;
    const int tn = min(MAX_SEQ_TILE, n - t0);
    if (tn <= 0) return;

    const unsigned char* wrow = nullptr;
    const bf16* srow = nullptr;
    if (row < rows) {
        wrow = W + (size_t)row * row_data;
        if (QT == 4 || QT == 8) {
            srow = (const bf16*)(W + (size_t)rows * row_data) + (size_t)row * groups;
        }
    }
    float acc[MAX_SEQ_TILE];
#pragma unroll
    for (int i = 0; i < MAX_SEQ_TILE; i++) acc[i] = 0.0f;

    for (int kc = 0; kc < cols; kc += KCHUNK) {
        const int kend = min(KCHUNK, cols - kc);
        for (int idx = threadIdx.x; idx < tn * KCHUNK; idx += blockDim.x) {
            int t = idx / KCHUNK;
            int k = idx - t * KCHUNK;
            xs[t][k] = (k < kend) ? x[(size_t)(t0 + t) * cols + kc + k] : (bf16)0;
        }
        __syncthreads();
        if (row < rows) {
            for (int i = lane; i < kend; i += 32) {
                float w = dq_t<QT>(wrow, srow, gs, kc + i);
                if (w != 0.0f) {
#pragma unroll
                    for (int t = 0; t < MAX_SEQ_TILE; t++) acc[t] += w * b2f(xs[t][i]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < MAX_SEQ_TILE; t++) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0 && row < rows) {
        for (int t = 0; t < tn; t++) {
            if (OUT_F32) ((float*)outv)[(size_t)(t0 + t) * rows + row] = acc[t];
            else ((bf16*)outv)[(size_t)(t0 + t) * rows + row] = f2b(acc[t]);
        }
    }
}

#define GEN_GEMV(NAME, QT, OUT_F32)                                                              \
    extern "C" __global__ void NAME(const unsigned char* W, const bf16* x, void* out, int rows,  \
                                    int cols, int n, int gs, int row_data, int groups) {         \
        gemv_body<QT, OUT_F32>(W, x, out, rows, cols, n, gs, row_data, groups);                  \
    }

GEN_GEMV(k_gemv_q4, 4, 0)
GEN_GEMV(k_gemv_q8, 8, 0)
GEN_GEMV(k_gemv_bf16w, 0, 0)
GEN_GEMV(k_gemv_f32w, 1, 0)
GEN_GEMV(k_gemv_q4_f32out, 4, 1)
GEN_GEMV(k_gemv_q8_f32out, 8, 1)
GEN_GEMV(k_gemv_bf16w_f32out, 0, 1)
GEN_GEMV(k_gemv_f32w_f32out, 1, 1)

// ===========================================================================
// Tensor-core prefill GEMM (bf16 mma.sync m16n8k16)
// ===========================================================================
//
// Prefill is compute-bound: with plain CUDA-core FMAs the int4 dequantise + FMA
// path runs at ~15 TFLOPS effective, while the same work on the (bf16) tensor
// cores is several times faster. This kernel keeps the quantized weights as the
// "stationary" operand: for every K-chunk each block dequantises a `BN x BK`
// weight tile into shared memory once and reuses it for `BM` tokens.
//
// Block tile  BM(128 tokens) x BN(64 rows), K-chunk 64, 256 threads (8 warps),
// warp tile 32 tokens x 32 rows => 32 fp32 accumulators per lane.

__device__ __forceinline__ unsigned pack2(bf16 lo, bf16 hi) {
    return (unsigned)lo | ((unsigned)hi << 16);
}

__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define TC_BM 128
#define TC_BN 64
#define TC_BK 64
#define TC_PAD 8

template <int QT>
__device__ __forceinline__ void gemm_tc_body(const unsigned char* W, const bf16* x, bf16* out,
                                             int rows, int cols, int n, int gs, int row_data,
                                             int groups) {
    __shared__ bf16 sW[TC_BN][TC_BK + TC_PAD];
    __shared__ bf16 sX[TC_BM][TC_BK + TC_PAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1;   // 0..3 -> 32 tokens each
    const int wn = warp & 1;    // 0..1  -> 32 rows each
    const int g = lane >> 2;    // group id 0..7
    const int t = lane & 3;     // thread in group 0..3
    const int r0 = blockIdx.x * TC_BN;
    const int n0 = blockIdx.y * TC_BM;

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int ns = 0; ns < 4; ns++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[m][ns][e] = 0.0f;

    const bf16* scales = nullptr;
    if (QT == 4 || QT == 8) scales = (const bf16*)(W + (size_t)rows * row_data);

    for (int kc = 0; kc < cols; kc += TC_BK) {
        // ---- weights: TC_BN rows x TC_BK cols ----
        for (int idx = tid; idx < TC_BN * TC_BK; idx += blockDim.x) {
            int rr = idx / TC_BK;
            int kk = idx - rr * TC_BK;
            int row = r0 + rr;
            int col = kc + kk;
            bf16 v = 0;
            if (row < rows && col < cols) {
                const unsigned char* wrow = W + (size_t)row * row_data;
                const bf16* srow = (QT == 4 || QT == 8) ? scales + (size_t)row * groups : nullptr;
                v = f2b(dq_t<QT>(wrow, srow, gs, col));
            }
            sW[rr][kk] = v;
        }
        // ---- activations: TC_BM tokens x TC_BK cols ----
        for (int idx = tid; idx < TC_BM * TC_BK; idx += blockDim.x) {
            int tt = idx / TC_BK;
            int kk = idx - tt * TC_BK;
            int tok = n0 + tt;
            int col = kc + kk;
            sX[tt][kk] = (tok < n && col < cols) ? x[(size_t)tok * cols + col] : (bf16)0;
        }
        __syncthreads();

        const int tok_base = wm * 32;
        const int row_base = wn * 32;
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            // A fragments (16 tokens x 16 k) for the two M sub-tiles
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; m++) {
                int tr = tok_base + m * 16;
                a[m][0] = pack2(sX[tr + g][kk + 2 * t], sX[tr + g][kk + 2 * t + 1]);
                a[m][1] = pack2(sX[tr + g + 8][kk + 2 * t], sX[tr + g + 8][kk + 2 * t + 1]);
                a[m][2] = pack2(sX[tr + g][kk + 2 * t + 8], sX[tr + g][kk + 2 * t + 9]);
                a[m][3] = pack2(sX[tr + g + 8][kk + 2 * t + 8], sX[tr + g + 8][kk + 2 * t + 9]);
            }
            // B fragments (16 k x 8 rows) for the four N sub-tiles
            unsigned b[4][2];
#pragma unroll
            for (int ns = 0; ns < 4; ns++) {
                int rr = row_base + ns * 8 + g;
                b[ns][0] = pack2(sW[rr][kk + 2 * t], sW[rr][kk + 2 * t + 1]);
                b[ns][1] = pack2(sW[rr][kk + 2 * t + 8], sW[rr][kk + 2 * t + 9]);
            }
#pragma unroll
            for (int m = 0; m < 2; m++)
#pragma unroll
                for (int ns = 0; ns < 4; ns++)
                    mma_m16n8k16(acc[m][ns][0], acc[m][ns][1], acc[m][ns][2], acc[m][ns][3],
                                 a[m][0], a[m][1], a[m][2], a[m][3], b[ns][0], b[ns][1]);
        }
        __syncthreads();
    }

    // ---- epilogue ----
#pragma unroll
    for (int m = 0; m < 2; m++) {
#pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int tok_a = n0 + wm * 32 + m * 16 + g;
            int tok_b = tok_a + 8;
            int row = r0 + wn * 32 + ns * 8 + 2 * t;
            if (tok_a < n && row < rows) out[(size_t)tok_a * rows + row] = f2b(acc[m][ns][0]);
            if (tok_a < n && row + 1 < rows) out[(size_t)tok_a * rows + row + 1] = f2b(acc[m][ns][1]);
            if (tok_b < n && row < rows) out[(size_t)tok_b * rows + row] = f2b(acc[m][ns][2]);
            if (tok_b < n && row + 1 < rows) out[(size_t)tok_b * rows + row + 1] = f2b(acc[m][ns][3]);
        }
    }
}

#define GEN_GEMM_TC(NAME, QT)                                                                     \
    extern "C" __global__ void NAME(const unsigned char* W, const bf16* x, bf16* out, int rows,   \
                                    int cols, int n, int gs, int row_data, int groups) {          \
        gemm_tc_body<QT>(W, x, out, rows, cols, n, gs, row_data, groups);                         \
    }
GEN_GEMM_TC(k_gemm_tc_q4, 4)
GEN_GEMM_TC(k_gemm_tc_q8, 8)
GEN_GEMM_TC(k_gemm_tc_bf16, 0)

// ===========================================================================
// Hyper-connections
// ===========================================================================

// mixed[n,h] = mean_hc( sigmoid(up @ silu(down @ normed / hc)) * normed )
template <int QT_D, int QT_U>
__device__ __forceinline__ void hc_mix_body(const unsigned char* D, const unsigned char* U, int hch,
                                            int low, int hc, int h, int gs, const bf16* normed,
                                            bf16* out, int n) {
    extern __shared__ float smem_hc[];
    float* lowv = smem_hc;
    float* wv = smem_hc + low;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    int d_row_data = (QT_D == 4) ? (hch / 2) : ((QT_D == 0) ? (hch * 2) : hch);
    int d_groups = (hch + gs - 1) / gs;
    int u_row_data = (QT_U == 4) ? (low / 2) : ((QT_U == 0) ? (low * 2) : low);
    int u_groups = (low + gs - 1) / gs;
    const bf16* d_scales = (const bf16*)(D + (size_t)low * d_row_data);
    const bf16* u_scales = (const bf16*)(U + (size_t)hch * u_row_data);
    for (int t = 0; t < n; t++) {
        const bf16* nr = normed + (size_t)t * hch;
        // one warp per output row: lanes split the reduction over `hch`
        for (int j = warp; j < low; j += nwarps) {
            const unsigned char* wrow = D + (size_t)j * d_row_data;
            const bf16* srow = d_scales + (size_t)j * d_groups;
            float local = 0.0f;
            for (int i = lane; i < hch; i += 32) local += dq_t<QT_D>(wrow, srow, gs, i) * b2f(nr[i]);
            local = warp_reduce_sum(local);
            if (lane == 0) lowv[j] = silu_f(local / (float)hc);
        }
        __syncthreads();
        for (int c = warp; c < hch; c += nwarps) {
            const unsigned char* wrow = U + (size_t)c * u_row_data;
            const bf16* srow = u_scales + (size_t)c * u_groups;
            float local = 0.0f;
            for (int j = lane; j < low; j += 32) local += dq_t<QT_U>(wrow, srow, gs, j) * lowv[j];
            local = warp_reduce_sum(local);
            if (lane == 0) wv[c] = local;
        }
        __syncthreads();
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float acc = 0.0f;
            for (int s = 0; s < hc; s++) {
                int idx = s * h + c;
                acc += sigmoid_f(wv[idx]) * b2f(nr[idx]);
            }
            out[(size_t)t * h + c] = f2b(acc / (float)hc);
        }
        __syncthreads();
    }
}

#define GEN_HC_MIX(NAME, QD, QU)                                                                  \
    extern "C" __global__ void NAME(const unsigned char* D, const unsigned char* U, int hch,      \
                                    int low, int hc, int h, int gs, const bf16* normed, bf16* out, \
                                    int n) {                                                      \
        hc_mix_body<QD, QU>(D, U, hch, low, hc, h, gs, normed, out, n);                            \
    }
// silu(x/hc) applied to the low-rank vector, emitted as bf16 for the up-projection
extern "C" __global__ void k_hc_low_act(const float* in, bf16* out, int len, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) out[i] = f2b(silu_f(in[i] / (float)hc));
}

// out[t,c] = mean_s sigmoid(wv[t, s*h+c]) * normed[t, s*h+c]
extern "C" __global__ void k_hc_combine(const bf16* wv, const bf16* normed, bf16* out, int n, int h, int hc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= h || t >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; s++) {
        int idx = s * h + c;
        acc += sigmoid_f(b2f(wv[(size_t)t * hc * h + idx])) * b2f(normed[(size_t)t * hc * h + idx]);
    }
    out[(size_t)t * h + c] = f2b(acc / (float)hc);
}

GEN_HC_MIX(k_hc_mix_q4, 4, 4)
GEN_HC_MIX(k_hc_mix_q8, 8, 8)
GEN_HC_MIX(k_hc_mix_bf16, 0, 0)
GEN_HC_MIX(k_hc_mix_f32, 1, 1)

// injection weights: out[n,hc] = 2*sigmoid((W @ normed)/hc)
extern "C" __global__ void k_hc_inject_weights(const bf16* W, const bf16* normed, float* out,
                                               int n, int hc, int hch) {
    int t = blockIdx.x;
    if (t >= n) return;
    const bf16* nr = normed + (size_t)t * hch;
    __shared__ float sdot;
    for (int j = 0; j < hc; j++) {
        const bf16* wrow = W + (size_t)j * hch;
        if (threadIdx.x == 0) sdot = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int i = threadIdx.x; i < hch; i += blockDim.x) local += b2f(wrow[i]) * b2f(nr[i]);
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&sdot, local);
        __syncthreads();
        if (threadIdx.x == 0) out[t * hc + j] = 2.0f * sigmoid_f(sdot / (float)hc);
        __syncthreads();
    }
}

// hyper[n, hc*h] += val[n,h] * inj[n,hc]
extern "C" __global__ void k_hc_inject(bf16* hyper, const bf16* val, const float* inj, int n, int hc, int h) {
    int t = blockIdx.x;
    if (t >= n) return;
    for (int s = 0; s < hc; s++) {
        float w = inj[t * hc + s];
        bf16* dst = hyper + ((size_t)t * hc + s) * h;
        const bf16* src = val + (size_t)t * h;
        for (int c = threadIdx.x; c < h; c += blockDim.x) dst[c] = f2b(b2f(dst[c]) + b2f(src[c]) * w);
    }
}

// hyper[n, hc*h] = x[n,h] broadcast to every stream
extern "C" __global__ void k_hc_broadcast(const bf16* x, bf16* hyper, int n, int hc, int h) {
    int t = blockIdx.x;
    if (t >= n) return;
    const bf16* src = x + (size_t)t * h;
    for (int s = 0; s < hc; s++) {
        bf16* dst = hyper + ((size_t)t * hc + s) * h;
        for (int c = threadIdx.x; c < h; c += blockDim.x) dst[c] = src[c];
    }
}

// RoPE angles for every token: cos/sin (n, rot/2) from the token positions.
extern "C" __global__ void k_rope_freqs(const u32* pos, const float* inv_freq, int n, int half,
                                        float* cos_out, float* sin_out) {
    int t = blockIdx.x;
    if (t >= n) return;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float a = (float)pos[t] * inv_freq[i];
        cos_out[(size_t)t * half + i] = __cosf(a);
        sin_out[(size_t)t * half + i] = __sinf(a);
    }
}

// ===========================================================================
// Causal depthwise conv1d + SiLU with per-sequence state
// ===========================================================================
// grid = (channel_blocks, num_seqs); each block walks its sequence's tokens in
// order, applying the same recurrence as the reference `causal_conv1d_fn`.
extern "C" __global__ void k_conv1d_silu(const bf16* x, const bf16* w, int channels, int k, int dilation,
                                         const u32* __restrict__ seq_offsets, const u32* counts,
                                         bf16* state, bf16* out, int nseq, int seq_stride, int state_stride) {
    int cb = blockIdx.x;
    int seq = blockIdx.y;
    if (seq >= nseq) return;
    int start = (int)seq_offsets[seq];
    int cnt = (int)counts[seq];
    if (cnt <= 0) return;
    int need = (k - 1) * dilation;
    int c0 = cb * blockDim.x;
    int ch = c0 + threadIdx.x;
    if (ch >= channels) return;

    // The per-channel state is private to this thread, so keep it in registers:
    // read once, shift in registers, write once at the end (a global
    // read-modify-write per token was losing the updates).
    const int CAP = 16;
    float st[16];
    bf16* srow = state + (size_t)seq * state_stride + (size_t)ch * need;
    for (int i = 0; i < need && i < CAP; i++) st[i] = b2f(srow[i]);

    for (int ti = 0; ti < cnt; ti++) {
        int t = start + ti;
        float xv = b2f(x[(size_t)t * channels + ch]);
        float acc = 0.0f;
        for (int j = 0; j < k; j++) {
            int idx = j * dilation;
            float v = (idx < need) ? st[idx] : xv;
            acc += b2f(w[(size_t)ch * k + j]) * v;
        }
        out[(size_t)t * channels + ch] = f2b(silu_f(acc));
        for (int i = 0; i < need - 1 && i + 1 < CAP; i++) st[i] = st[i + 1];
        if (need > 0 && need - 1 < CAP) st[need - 1] = xv;
    }
    for (int i = 0; i < need && i < CAP; i++) srow[i] = f2b(st[i]);
}

// ===========================================================================
// Gated DeltaNet recurrent step
// ===========================================================================
// grid = (nseq, nv_heads); block walks the sequence's tokens. The state
// (kd x vd fp32) lives in shared memory.
extern "C" __global__ void k_deltanet(const bf16* qkv, const bf16* bproj, const bf16* aproj,
                                      const bf16* a_log, const bf16* dt_bias, float* state,
                                      const u32* __restrict__ seq_offsets, const u32* counts,
                                      bf16* out, int nseq, int nv, int nk, int kd, int vd,
                                      int state_stride, float eps) {
    int seq = blockIdx.x;
    int hv = blockIdx.y;
    if (seq >= nseq || hv >= nv) return;
    extern __shared__ float smem[];
    float* S = smem;  // kd * vd
    int cnt = (int)counts[seq];
    if (cnt <= 0) return;
    int start = (int)seq_offsets[seq];
    int group = nv / nk;
    int kh = hv / group;
    int key_dim = nk * kd;
    int value_dim = nv * vd;
    int row_len = 2 * key_dim + value_dim;
    float* Sg = state + (size_t)seq * state_stride + (size_t)hv * kd * vd;
    for (int i = threadIdx.x; i < kd * vd; i += blockDim.x) S[i] = Sg[i];
    __syncthreads();
    for (int ti = 0; ti < cnt; ti++) {
        int t = start + ti;
        const bf16* row = qkv + (size_t)t * row_len;
        const bf16* qrow = row + kh * kd;
        const bf16* krow = row + key_dim + kh * kd;
        const bf16* vrow = row + 2 * key_dim + hv * vd;
        float a = b2f(aproj[t * nv + hv]);
        float dt = b2f(dt_bias[hv]);
        float A = b2f(a_log[hv]);
        float g = -__expf(A) * log1pf(__expf(a + dt));
        float decay = __expf(g);
        float beta = sigmoid_f(b2f(bproj[t * nv + hv]));
        // l2 norm of q and k (block-wide reduction)
        __shared__ float qsum, ksum, qscale, kscale;
        if (threadIdx.x == 0) {
            qsum = 0.0f;
            ksum = 0.0f;
        }
        __syncthreads();
        float qss = 0.0f, kss = 0.0f;
        for (int i = threadIdx.x; i < kd; i += blockDim.x) {
            float qv = b2f(qrow[i]), kv = b2f(krow[i]);
            qss += qv * qv;
            kss += kv * kv;
        }
        qss = warp_reduce_sum(qss);
        kss = warp_reduce_sum(kss);
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(&qsum, qss);
            atomicAdd(&ksum, kss);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            qscale = rsqrtf(qsum + eps) * rsqrtf((float)kd);
            kscale = rsqrtf(ksum + eps);
        }
        __syncthreads();
        // S *= decay
        for (int i = threadIdx.x; i < kd * vd; i += blockDim.x) S[i] *= decay;
        __syncthreads();
        // delta = (v - S^T k) * beta ; S += k (x) delta ; out = S^T q
        // One warp per v-dim column would need kd*vd work; use column blocks:
        for (int vv = threadIdx.x; vv < vd; vv += blockDim.x) {
            float kv_mem = 0.0f;
            for (int kk = 0; kk < kd; kk++) kv_mem += S[kk * vd + vv] * (b2f(krow[kk]) * kscale);
            float delta = (b2f(vrow[vv]) - kv_mem) * beta;
            for (int kk = 0; kk < kd; kk++) S[kk * vd + vv] += (b2f(krow[kk]) * kscale) * delta;
            float acc = 0.0f;
            for (int kk = 0; kk < kd; kk++) acc += S[kk * vd + vv] * b2f(qrow[kk]);
            out[(size_t)t * value_dim + hv * vd + vv] = f2b(acc * qscale);
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < kd * vd; i += blockDim.x) Sg[i] = S[i];
}

// ===========================================================================
// Indexed attention: q/k norm + partial RoPE, kv append, indexer, attention
// ===========================================================================

// q/delta-gate/k/v projections post-processing:
//  - q: per-head RMSNorm + partial RoPE, gate: sigmoid
//  - k: per-head RMSNorm + partial RoPE, v: copy
extern "C" __global__ void k_qkv_norm_rope(const bf16* qproj, const bf16* kproj, const bf16* vproj,
                                           const bf16* qn_w, const bf16* kn_w, const float* cos,
                                           const float* sin, int nq, int nkv, int hd, int rot,
                                           float eps, bf16* q_out, bf16* gate_out, bf16* k_out, bf16* v_out) {
    int t = blockIdx.x;
    int n = gridDim.x;
    if (t >= n) return;
    // q + gate (interleaved per head)
    __shared__ float ssum;
    for (int hh = 0; hh < nq; hh++) {
        const bf16* blk = qproj + ((size_t)t * nq + hh) * hd * 2;
        bf16* qd = q_out + ((size_t)t * nq + hh) * hd;
        bf16* gd = gate_out + ((size_t)t * nq + hh) * hd;
        if (threadIdx.x == 0) ssum = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            float v = b2f(blk[i]);
            local += v * v;
        }
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
        __syncthreads();
        float scale = rsqrtf(ssum / (float)hd + eps);
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            qd[i] = f2b(b2f(blk[i]) * scale * (b2f(qn_w[i]) + 1.0f));
            gd[i] = f2b(sigmoid_f(b2f(blk[hd + i])));
        }
        __syncthreads();
        // partial rope
        for (int i = threadIdx.x; i < rot / 2; i += blockDim.x) {
            float c = cos[i], s = sin[i];
            float x1 = b2f(qd[i]), x2 = b2f(qd[i + rot / 2]);
            qd[i] = f2b(x1 * c - x2 * s);
            qd[i + rot / 2] = f2b(x2 * c + x1 * s);
        }
        __syncthreads();
    }
    for (int hh = 0; hh < nkv; hh++) {
        const bf16* kk = kproj + ((size_t)t * nkv + hh) * hd;
        bf16* kd = k_out + ((size_t)t * nkv + hh) * hd;
        bf16* vd = v_out + ((size_t)t * nkv + hh) * hd;
        const bf16* vs = vproj + ((size_t)t * nkv + hh) * hd;
        if (threadIdx.x == 0) ssum = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            float v = b2f(kk[i]);
            local += v * v;
        }
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
        __syncthreads();
        float scale = rsqrtf(ssum / (float)hd + eps);
        for (int i = threadIdx.x; i < hd; i += blockDim.x) {
            kd[i] = f2b(b2f(kk[i]) * scale * (b2f(kn_w[i]) + 1.0f));
            vd[i] = vs[i];
        }
        __syncthreads();
        for (int i = threadIdx.x; i < rot / 2; i += blockDim.x) {
            float c = cos[i], s = sin[i];
            float x1 = b2f(kd[i]), x2 = b2f(kd[i + rot / 2]);
            kd[i] = f2b(x1 * c - x2 * s);
            kd[i + rot / 2] = f2b(x2 * c + x1 * s);
        }
        __syncthreads();
    }
}

// writes k/v rows into the paged KV cache
extern "C" __global__ void k_kv_append(const bf16* k, const bf16* v, const u32* slots, int kv_row,
                                       bf16* kv_k, bf16* kv_v, int n) {
    int t = blockIdx.x;
    if (t >= n) return;
    u32 slot = slots[t];
    bf16* kd = kv_k + (size_t)slot * kv_row;
    bf16* vd = kv_v + (size_t)slot * kv_row;
    const bf16* ks = k + (size_t)t * kv_row;
    const bf16* vs = v + (size_t)t * kv_row;
    for (int i = threadIdx.x; i < kv_row; i += blockDim.x) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

// int8 KV append: one block per (token, kv head); per-row scale = amax/127.
extern "C" __global__ void k_kv_append_i8(const bf16* k, const bf16* v, const u32* slots, int nkv, int hd,
                                         signed char* kv_k, signed char* kv_v, float* sk, float* sv, int n) {
    int t = blockIdx.x;
    int kvh = blockIdx.y;
    if (t >= n || kvh >= nkv) return;
    u32 slot = slots[t];
    int kv_row = nkv * hd;
    const bf16* ks = k + (size_t)t * kv_row + kvh * hd;
    const bf16* vs = v + (size_t)t * kv_row + kvh * hd;
    __shared__ float sk_amax, sv_amax;
    if (threadIdx.x == 0) {
        sk_amax = 0.0f;
        sv_amax = 0.0f;
    }
    __syncthreads();
    float ka = 0.0f, va = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        ka = fmaxf(ka, fabsf(b2f(ks[i])));
        va = fmaxf(va, fabsf(b2f(vs[i])));
    }
    ka = warp_reduce_max(ka);
    va = warp_reduce_max(va);
    if ((threadIdx.x & 31) == 0) {
        atomicMax((int*)&sk_amax, __float_as_int(ka));
        atomicMax((int*)&sv_amax, __float_as_int(va));
    }
    __syncthreads();
    float kscale = sk_amax > 0.0f ? sk_amax / 127.0f : 0.0f;
    float vscale = sv_amax > 0.0f ? sv_amax / 127.0f : 0.0f;
    if (threadIdx.x == 0) {
        sk[(size_t)slot * nkv + kvh] = kscale;
        sv[(size_t)slot * nkv + kvh] = vscale;
    }
    signed char* kd = kv_k + (size_t)slot * kv_row + kvh * hd;
    signed char* vd = kv_v + (size_t)slot * kv_row + kvh * hd;
    float kinv = kscale > 0.0f ? 1.0f / kscale : 0.0f;
    float vinv = vscale > 0.0f ? 1.0f / vscale : 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        kd[i] = (signed char)__float2int_rn(b2f(ks[i]) * kinv);
        vd[i] = (signed char)__float2int_rn(b2f(vs[i]) * vinv);
    }
}

// int8 attention: same structure as k_attention but K/V are int8 + per-row scales.
extern "C" __global__ void k_attention_i8(const bf16* q, const signed char* kv_k, const signed char* kv_v,
                                          const float* sk, const float* sv, const u32* indices,
                                          const u32* kv_len, const u32* seq_of_token,
                                          const u32* block_table, int max_blocks, int block_size,
                                          int nq, int nkv, int hd, int use_index, int nsets,
                                          float scale, bf16* out) {
    int t = blockIdx.x;
    int kvh = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int group = nq / nkv;
    if (warp >= group) return;
    int qh = kvh * group + warp;
    const int per_lane = hd / 32;
    float qreg[8];
    const bf16* qrow = q + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) qreg[j] = b2f(qrow[lane + j * 32]);
    float acc[8];
    for (int j = 0; j < per_lane; j++) acc[j] = 0.0f;
    float m = -1e30f, l = 0.0f;
    int kv_row = nkv * hd;
    const u32* bt = block_table + (size_t)seq_of_token[t] * max_blocks;
    int count = use_index ? nsets : (int)kv_len[t];
    for (int ii = 0; ii < count; ii++) {
        u32 slot;
        if (use_index) {
            slot = indices[(size_t)t * nsets + ii];
            if (slot == 0xFFFFFFFFu) continue;
        } else {
            int p = ii;
            int block = (int)bt[p / block_size];
            slot = (u32)block * (u32)block_size + (u32)(p % block_size);
        }
        int si = (int)slot * nkv + kvh;
        float ksc = sk[si], vsc = sv[si];
        const signed char* krow = kv_k + (size_t)slot * kv_row + kvh * hd;
        float s = 0.0f;
        for (int j = 0; j < per_lane; j++) s += qreg[j] * ((float)krow[lane + j * 32] * ksc);
        s = warp_reduce_sum(s);
        s = __shfl_sync(0xffffffffu, s, 0);
        s *= scale;
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new);
        float p = __expf(s - m_new);
        l = l * corr + p;
        const signed char* vrow = kv_v + (size_t)slot * kv_row + kvh * hd;
        for (int j = 0; j < per_lane; j++) acc[j] = acc[j] * corr + p * ((float)vrow[lane + j * 32] * vsc);
        m = m_new;
    }
    float inv = 1.0f / l;
    bf16* orow = out + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) orow[lane + j * 32] = f2b(acc[j] * inv);
}

// int4 KV append: same as the int8 version, but two 4-bit values per byte
// (low nibble = even index, value = nibble-8; range -8..7, scale = amax/7).
extern "C" __global__ void k_kv_append_i4(const bf16* k, const bf16* v, const u32* slots, int nkv, int hd,
                                         unsigned char* kv_k, unsigned char* kv_v, float* sk, float* sv, int n) {
    int t = blockIdx.x;
    int kvh = blockIdx.y;
    if (t >= n || kvh >= nkv) return;
    u32 slot = slots[t];
    int kv_row = nkv * hd;
    int row_bytes = kv_row / 2;
    const bf16* ks = k + (size_t)t * kv_row + kvh * hd;
    const bf16* vs = v + (size_t)t * kv_row + kvh * hd;
    __shared__ float sk_amax, sv_amax;
    if (threadIdx.x == 0) {
        sk_amax = 0.0f;
        sv_amax = 0.0f;
    }
    __syncthreads();
    float ka = 0.0f, va = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        ka = fmaxf(ka, fabsf(b2f(ks[i])));
        va = fmaxf(va, fabsf(b2f(vs[i])));
    }
    ka = warp_reduce_max(ka);
    va = warp_reduce_max(va);
    if ((threadIdx.x & 31) == 0) {
        atomicMax((int*)&sk_amax, __float_as_int(ka));
        atomicMax((int*)&sv_amax, __float_as_int(va));
    }
    __syncthreads();
    float kscale = sk_amax > 0.0f ? sk_amax / 7.0f : 0.0f;
    float vscale = sv_amax > 0.0f ? sv_amax / 7.0f : 0.0f;
    if (threadIdx.x == 0) {
        sk[(size_t)slot * nkv + kvh] = kscale;
        sv[(size_t)slot * nkv + kvh] = vscale;
    }
    unsigned char* kd = kv_k + (size_t)slot * row_bytes + kvh * (hd / 2);
    unsigned char* vd = kv_v + (size_t)slot * row_bytes + kvh * (hd / 2);
    float kinv = kscale > 0.0f ? 1.0f / kscale : 0.0f;
    float vinv = vscale > 0.0f ? 1.0f / vscale : 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        int qk = (int)__float2int_rn(b2f(ks[i]) * kinv) + 8;
        int qv = (int)__float2int_rn(b2f(vs[i]) * vinv) + 8;
        qk = max(0, min(15, qk));
        qv = max(0, min(15, qv));
        int byte = (kvh * (hd / 2)) + (i >> 1);
        if ((i & 1) == 0) {
            kd[i >> 1] = (unsigned char)((kd[i >> 1] & 0xF0) | qk);
            vd[i >> 1] = (unsigned char)((vd[i >> 1] & 0xF0) | qv);
        } else {
            kd[i >> 1] = (unsigned char)((kd[i >> 1] & 0x0F) | (qk << 4));
            vd[i >> 1] = (unsigned char)((vd[i >> 1] & 0x0F) | (qv << 4));
        }
        (void)byte;
    }
}

__device__ __forceinline__ float deq_nib(const unsigned char* row, int idx, float scale) {
    unsigned char byte = row[idx >> 1];
    int nib = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
    return (float)(nib - 8) * scale;
}

// int4 attention (same structure as the int8 kernel).
extern "C" __global__ void k_attention_i4(const bf16* q, const unsigned char* kv_k, const unsigned char* kv_v,
                                          const float* sk, const float* sv, const u32* indices,
                                          const u32* kv_len, const u32* seq_of_token,
                                          const u32* block_table, int max_blocks, int block_size,
                                          int nq, int nkv, int hd, int use_index, int nsets,
                                          float scale, bf16* out) {
    int t = blockIdx.x;
    int kvh = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int group = nq / nkv;
    if (warp >= group) return;
    int qh = kvh * group + warp;
    const int per_lane = hd / 32;
    float qreg[8];
    const bf16* qrow = q + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) qreg[j] = b2f(qrow[lane + j * 32]);
    float acc[8];
    for (int j = 0; j < per_lane; j++) acc[j] = 0.0f;
    float m = -1e30f, l = 0.0f;
    int kv_row = nkv * hd;
    int row_bytes = kv_row / 2;
    const u32* bt = block_table + (size_t)seq_of_token[t] * max_blocks;
    int count = use_index ? nsets : (int)kv_len[t];
    for (int ii = 0; ii < count; ii++) {
        u32 slot;
        if (use_index) {
            slot = indices[(size_t)t * nsets + ii];
            if (slot == 0xFFFFFFFFu) continue;
        } else {
            int p = ii;
            int block = (int)bt[p / block_size];
            slot = (u32)block * (u32)block_size + (u32)(p % block_size);
        }
        int si = (int)slot * nkv + kvh;
        float ksc = sk[si], vsc = sv[si];
        const unsigned char* krow = kv_k + (size_t)slot * row_bytes + kvh * (hd / 2);
        const unsigned char* vrow = kv_v + (size_t)slot * row_bytes + kvh * (hd / 2);
        float s = 0.0f;
        for (int j = 0; j < per_lane; j++) s += qreg[j] * deq_nib(krow, lane + j * 32, ksc);
        s = warp_reduce_sum(s);
        s = __shfl_sync(0xffffffffu, s, 0);
        s *= scale;
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new);
        float p = __expf(s - m_new);
        l = l * corr + p;
        for (int j = 0; j < per_lane; j++) acc[j] = acc[j] * corr + p * deq_nib(vrow, lane + j * 32, vsc);
        m = m_new;
    }
    float inv = 1.0f / l;
    bf16* orow = out + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) orow[lane + j * 32] = f2b(acc[j] * inv);
}

// int4 indexer keys: quantize (pool) and dequantize (score) with a per-group scale.
extern "C" __global__ void k_indexer_pool_i4_store(const float* pooled, unsigned char* comp_i4,
                                                   float* comp_scale, int group, int ihd) {
    int gid = blockIdx.x;
    int base = gid * ihd;
    __shared__ float amax;
    if (threadIdx.x == 0) amax = 0.0f;
    __syncthreads();
    float a = 0.0f;
    for (int i = threadIdx.x; i < ihd; i += blockDim.x) a = fmaxf(a, fabsf(pooled[base + i]));
    a = warp_reduce_max(a);
    if ((threadIdx.x & 31) == 0) atomicMax((int*)&amax, __float_as_int(a));
    __syncthreads();
    float qs = amax > 0.0f ? amax / 7.0f : 0.0f;
    float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
    unsigned char* dst = comp_i4 + (size_t)gid * (ihd / 2);
    for (int i = threadIdx.x; i < ihd; i += blockDim.x) {
        int q = (int)__float2int_rn(pooled[base + i] * inv) + 8;
        q = max(0, min(15, q));
        if ((i & 1) == 0) dst[i >> 1] = (unsigned char)((dst[i >> 1] & 0xF0) | q);
        else dst[i >> 1] = (unsigned char)((dst[i >> 1] & 0x0F) | (q << 4));
    }
    if (threadIdx.x == 0) comp_scale[group] = qs;
}

// Indexer q: per-head RMSNorm + partial RoPE; also emits the raw (pre-norm) keys
// used for pooling.
extern "C" __global__ void k_indexer_q(const bf16* qk, const bf16* qn_w, const float* cos, const float* sin,
                                       int nh, int nkv, int ihd, int rot, float eps,
                                       bf16* q_out, bf16* raw_k) {
    int t = blockIdx.x;
    int n = gridDim.x;
    if (t >= n) return;
    int total = (nh + nkv) * ihd;
    __shared__ float ssum;
    for (int hh = 0; hh < nh; hh++) {
        const bf16* src = qk + (size_t)t * total + hh * ihd;
        bf16* dst = q_out + ((size_t)t * nh + hh) * ihd;
        if (threadIdx.x == 0) ssum = 0.0f;
        __syncthreads();
        float local = 0.0f;
        for (int i = threadIdx.x; i < ihd; i += blockDim.x) {
            float v = b2f(src[i]);
            local += v * v;
        }
        local = warp_reduce_sum(local);
        if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
        __syncthreads();
        float scale = rsqrtf(ssum / (float)ihd + eps);
        for (int i = threadIdx.x; i < ihd; i += blockDim.x) dst[i] = f2b(b2f(src[i]) * scale * (b2f(qn_w[i]) + 1.0f));
        __syncthreads();
        for (int i = threadIdx.x; i < rot / 2; i += blockDim.x) {
            float c = cos[i], s = sin[i];
            float x1 = b2f(dst[i]), x2 = b2f(dst[i + rot / 2]);
            dst[i] = f2b(x1 * c - x2 * s);
            dst[i + rot / 2] = f2b(x2 * c + x1 * s);
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < nkv * ihd; i += blockDim.x) {
        raw_k[(size_t)t * nkv * ihd + i] = qk[(size_t)t * total + nh * ihd + i];
    }
}

// Indexer pooling: for each sequence walk the new tokens, append the raw key +
// cos/sin to the group tail and, when the group completes, mean-pool it, apply
// k_layernorm and RoPE with the group-start angles, then store the compressed key
// (bf16, or int8 with a per-group scale when `is_i8`).
extern "C" __global__ void k_indexer_pool(const bf16* raw_k, const float* cos, const float* sin,
                                          const u32* __restrict__ seq_offsets, const u32* counts,
                                          int ihd, int gs, int half, float eps, const bf16* kn_w,
                                          bf16* tail_k, float* tail_cos, float* tail_sin, int* tail_len,
                                          bf16* comp_bf16, signed char* comp_i8, float* comp_scale,
                                          int* comp_groups, int idx_bits, int groups_max, int stride_comp) {
    int seq = blockIdx.x;
    int cnt = (int)counts[seq];
    if (cnt <= 0) return;
    int start = (int)seq_offsets[seq];
    bf16* tk = tail_k + (size_t)seq * gs * ihd;
    float* tc = tail_cos + (size_t)seq * gs * half;
    float* ts = tail_sin + (size_t)seq * gs * half;
    bf16* cp = comp_bf16 + (size_t)seq * stride_comp;
    signed char* cp8 = comp_i8 + (size_t)seq * stride_comp;
    float* cps = comp_scale + (size_t)seq * groups_max;
    int tl = tail_len[seq];
    for (int ti = 0; ti < cnt; ti++) {
        int t = start + ti;
        int slot = tl;
        for (int i = threadIdx.x; i < ihd; i += blockDim.x) tk[slot * ihd + i] = raw_k[(size_t)t * ihd + i];
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            tc[slot * half + i] = cos[(size_t)t * half + i];
            ts[slot * half + i] = sin[(size_t)t * half + i];
        }
        tl++;
        __syncthreads();
        if (tl == gs) {
            int g = comp_groups[seq];
            __shared__ float ssum;
            if (threadIdx.x == 0) ssum = 0.0f;
            __syncthreads();
            // pooled value in shared memory (ihd <= 128)
            extern __shared__ float pooled[];
            for (int i = threadIdx.x; i < ihd; i += blockDim.x) {
                float acc = 0.0f;
                for (int j = 0; j < gs; j++) acc += b2f(tk[j * ihd + i]);
                pooled[i] = acc / (float)gs;
            }
            __syncthreads();
            float local = 0.0f;
            for (int i = threadIdx.x; i < ihd; i += blockDim.x) local += pooled[i] * pooled[i];
            local = warp_reduce_sum(local);
            if ((threadIdx.x & 31) == 0) atomicAdd(&ssum, local);
            __syncthreads();
            float scale = rsqrtf(ssum / (float)ihd + eps);
            for (int i = threadIdx.x; i < ihd; i += blockDim.x)
                pooled[i] = pooled[i] * scale * (b2f(kn_w[i]) + 1.0f);
            __syncthreads();
            for (int i = threadIdx.x; i < half; i += blockDim.x) {
                float c = tc[i], s = ts[i];
                float x1 = pooled[i], x2 = pooled[i + half];
                pooled[i] = x1 * c - x2 * s;
                pooled[i + half] = x2 * c + x1 * s;
            }
            __syncthreads();
            if ((idx_bits == 4 || idx_bits == 8) && g < groups_max) {
                __shared__ float amax;
                if (threadIdx.x == 0) amax = 0.0f;
                __syncthreads();
                float a = 0.0f;
                for (int i = threadIdx.x; i < ihd; i += blockDim.x) a = fmaxf(a, fabsf(pooled[i]));
                a = warp_reduce_max(a);
                if ((threadIdx.x & 31) == 0) atomicMax((int*)&amax, __float_as_int(a));
                __syncthreads();
                float qmax = idx_bits == 4 ? 7.0f : 127.0f;
                float qs = amax > 0.0f ? amax / qmax : 0.0f;
                float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
                if (idx_bits == 4) {
                    unsigned char* dst = (unsigned char*)(cp8 + (size_t)g * (ihd / 2));
                    for (int i = threadIdx.x; i < ihd; i += blockDim.x) {
                        int q = (int)__float2int_rn(pooled[i] * inv) + 8;
                        q = max(0, min(15, q));
                        if ((i & 1) == 0) dst[i >> 1] = (unsigned char)((dst[i >> 1] & 0xF0) | q);
                        else dst[i >> 1] = (unsigned char)((dst[i >> 1] & 0x0F) | (q << 4));
                    }
                } else {
                    for (int i = threadIdx.x; i < ihd; i += blockDim.x)
                        cp8[(size_t)g * ihd + i] = (signed char)__float2int_rn(pooled[i] * inv);
                }
                if (threadIdx.x == 0) cps[g] = qs;
            } else if (idx_bits == 0 && g < groups_max) {
                for (int i = threadIdx.x; i < ihd; i += blockDim.x) cp[(size_t)g * ihd + i] = f2b(pooled[i]);
            }
            if (threadIdx.x == 0 && g < groups_max) comp_groups[seq] = g + 1;
            __syncthreads();
            tl = 0;
            __syncthreads();
        }
    }
    tail_len[seq] = tl;
}

// Indexer scores (tiled): grid = (queries_in_tile, group_chunks). Each block scores
// up to 4096 compressed groups for `q_tile` queries, one thread per group.
// score[t, g] = sum_h relu(dot(q_h, comp_g)) / sqrt(ihd); groups that are not
// complete at this token's position are -inf. Compressed keys live per sequence
// slot and may be bf16 or int8 (with a per-group scale).
extern "C" __global__ void k_indexer_scores(const bf16* q_idx, const bf16* comp_bf16,
                                            const signed char* comp_i8, const float* comp_scale,
                                            const u32* seq_of_token, int stride_comp, int groups_max,
                                            int idx_bits, const u32* complete_groups, int nh, int ihd,
                                            int q_tile, int g_count, float* scores, int score_stride) {
    int t = blockIdx.x;
    int chunk = blockIdx.y;
    if (t >= q_tile) return;
    int start = chunk * 4096;
    int end = min(start + 4096, g_count);
    int cg = (int)complete_groups[t];
    u32 seq = seq_of_token[t];
    const bf16* kb = comp_bf16 + (size_t)seq * stride_comp;
    const signed char* k8 = comp_i8 + (size_t)seq * stride_comp;
    const float* kscale = comp_scale + (size_t)seq * groups_max;
    float inv = rsqrtf((float)ihd);
    for (int g = start + threadIdx.x; g < end; g += blockDim.x) {
        if (g >= cg) {
            scores[(size_t)t * score_stride + g] = -1e30f;
            continue;
        }
        float acc = 0.0f;
        for (int hh = 0; hh < nh; hh++) {
            const bf16* qh = q_idx + ((size_t)t * nh + hh) * ihd;
            float local = 0.0f;
            if (idx_bits == 4) {
                const unsigned char* kg = (const unsigned char*)(k8 + (size_t)g * (ihd / 2));
                float s = kscale[g];
                for (int i = 0; i < ihd; i++) {
                    unsigned char byte = kg[i >> 1];
                    int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
                    local += b2f(qh[i]) * ((float)(nib - 8) * s);
                }
            } else if (idx_bits == 8) {
                const signed char* kg = k8 + (size_t)g * ihd;
                float s = kscale[g];
                for (int i = 0; i < ihd; i++) local += b2f(qh[i]) * ((float)kg[i] * s);
            } else {
                const bf16* kg = kb + (size_t)g * ihd;
                for (int i = 0; i < ihd; i++) local += b2f(qh[i]) * b2f(kg[i]);
            }
            acc += local > 0.0f ? local : 0.0f;
        }
        scores[(size_t)t * score_stride + g] = acc * inv;
    }
}

__device__ __forceinline__ void bitonic_sort_desc(float* vals, u32* idx, int n) {
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
                int a = i + ((i / stride) << 1) * stride - (i % stride);
                int b = a + stride;
                bool asc = ((a / size) & 1) == 0;  // we always sort descending
                asc = !asc;
                bool swap;
                if (asc) swap = vals[a] < vals[b];
                else swap = vals[a] > vals[b];
                if (swap) {
                    float tv = vals[a];
                    vals[a] = vals[b];
                    vals[b] = tv;
                    u32 ti = idx[a];
                    idx[a] = idx[b];
                    idx[b] = ti;
                }
            }
            __syncthreads();
        }
    }
}

// Top-k of a chunk of scores. grid = (queries_in_tile, n_chunks); each block sorts
// one 4096-element chunk of the score row in shared memory and writes its best `k`.
extern "C" __global__ void k_topk_chunk(const float* scores, int score_stride, int total_len, int k,
                                        int n_chunks, float* out_vals, u32* out_idx) {
    extern __shared__ float smem[];
    int chunk = blockIdx.y;
    int token = blockIdx.x;
    int start = chunk * 4096;
    int chunk_len = min(4096, total_len - start);
    if (chunk_len <= 0) return;
    int pad = 1;
    while (pad < chunk_len) pad <<= 1;
    float* vals = smem;
    u32* idx = (u32*)(smem + pad);
    for (int i = threadIdx.x; i < pad; i += blockDim.x) {
        if (i < chunk_len) {
            vals[i] = scores[(size_t)token * score_stride + start + i];
            idx[i] = start + i;
        } else {
            vals[i] = -1e30f;
            idx[i] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();
    bitonic_sort_desc(vals, idx, pad);
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        out_vals[((size_t)token * n_chunks + chunk) * k + i] = vals[i];
        out_idx[((size_t)token * n_chunks + chunk) * k + i] = idx[i];
    }
}

// Expand selected groups into physical KV slots (plus the unfinished tail group).
extern "C" __global__ void k_indexer_expand(const float* sel_vals, const u32* sel_idx, int k,
                                            const u32* seq_of_token, const u32* pos,
                                            const u32* complete_groups, int gs, int block_size,
                                            int max_blocks, const u32* block_table, int nsets,
                                            u32* out_slots, int q_off) {
    int t = blockIdx.x;
    if (blockIdx.y != 0) return;
    int gt = t + q_off;
    int w = 0;
    u32 seq = seq_of_token[gt];
    const u32* bt = block_table + (size_t)seq * max_blocks;
    for (int s = 0; s < k; s++) {
        float v = sel_vals[(size_t)t * k + s];
        u32 g = sel_idx[(size_t)t * k + s];
        if (g == 0xFFFFFFFFu || v <= -1e29f) continue;
        for (int j = 0; j < gs; j++) {
            int p = (int)g * gs + j;
            int block = (int)bt[p / block_size];
            u32 slot = (u32)block * (u32)block_size + (u32)(p % block_size);
            if (w < nsets) out_slots[(size_t)gt * nsets + w] = slot;
            w++;
        }
    }
    int cg = (int)complete_groups[gt];
    int p = (int)pos[gt];
    for (int tt = cg * gs; tt <= p; tt++) {
        int block = (int)bt[tt / block_size];
        u32 slot = (u32)block * (u32)block_size + (u32)(tt % block_size);
        if (w < nsets) out_slots[(size_t)gt * nsets + w] = slot;
        w++;
    }
    for (; w < nsets; w++) out_slots[(size_t)gt * nsets + w] = 0xFFFFFFFFu;
}

// Decode/prefill attention over the paged KV cache.
// grid = (n_tokens, num_kv_heads); block = 8 warps; warp `w` owns query head
// `kv_head * group + w` (only warps < group are active) and keeps the online
// softmax accumulators for `head_dim` in registers.
extern "C" __global__ void k_attention(const bf16* q, const bf16* kv_k, const bf16* kv_v,
                                       const u32* indices, const u32* kv_len, const u32* seq_of_token,
                                       const u32* block_table, int max_blocks, int block_size,
                                       int nq, int nkv, int hd, int use_index, int nsets,
                                       float scale, bf16* out) {
    int t = blockIdx.x;
    int kvh = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int group = nq / nkv;
    if (warp >= group) return;
    int qh = kvh * group + warp;
    const int per_lane = hd / 32;
    float qreg[8];
    const bf16* qrow = q + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) qreg[j] = b2f(qrow[lane + j * 32]);
    float acc[8];
    for (int j = 0; j < per_lane; j++) acc[j] = 0.0f;
    float m = -1e30f, l = 0.0f;
    int kv_row = nkv * hd;
    const u32* bt = block_table + (size_t)seq_of_token[t] * max_blocks;
    int count = use_index ? nsets : (int)kv_len[t];
    for (int ii = 0; ii < count; ii++) {
        u32 slot;
        if (use_index) {
            slot = indices[(size_t)t * nsets + ii];
            if (slot == 0xFFFFFFFFu) continue;
        } else {
            int p = ii;
            int block = (int)bt[p / block_size];
            slot = (u32)block * (u32)block_size + (u32)(p % block_size);
        }
        const bf16* krow = kv_k + (size_t)slot * kv_row + kvh * hd;
        float s = 0.0f;
        for (int j = 0; j < per_lane; j++) s += qreg[j] * b2f(krow[lane + j * 32]);
        s = warp_reduce_sum(s);
        s = __shfl_sync(0xffffffffu, s, 0);
        s *= scale;
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new);
        float p = __expf(s - m_new);
        l = l * corr + p;
        const bf16* vrow = kv_v + (size_t)slot * kv_row + kvh * hd;
        for (int j = 0; j < per_lane; j++) acc[j] = acc[j] * corr + p * b2f(vrow[lane + j * 32]);
        m = m_new;
    }
    float inv = 1.0f / l;
    bf16* orow = out + ((size_t)t * nq + qh) * hd;
    for (int j = 0; j < per_lane; j++) orow[lane + j * 32] = f2b(acc[j] * inv);
}

// ===========================================================================
// MoE
// ===========================================================================

// router: logits = gate @ x ; softmax (fp32) ; top-k ; optional renormalisation.
// One warp per expert chunk, then a serial exact top-k over the 256 probabilities.
template <int QT>
__device__ __forceinline__ void moe_router_body(const unsigned char* gate, const bf16* x, int n, int ne,
                                                int h, int topk, int norm_topk, int gs, int row_data,
                                                int groups, u32* idx_out, float* w_out) {
    extern __shared__ float smem[];  // ne floats
    int t = blockIdx.x;
    if (t >= n) return;
    const bf16* xr = x + (size_t)t * h;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    const bf16* scales = (const bf16*)(gate + (size_t)ne * row_data);
    for (int e = warp; e < ne; e += nwarps) {
        const unsigned char* wrow = gate + (size_t)e * row_data;
        const bf16* srow = scales + (size_t)e * groups;
        float local = 0.0f;
        for (int i = lane; i < h; i += 32) local += dq_t<QT>(wrow, srow, gs, i) * b2f(xr[i]);
        local = warp_reduce_sum(local);
        if (lane == 0) smem[e] = local;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -1e30f;
        for (int e = 0; e < ne; e++) m = fmaxf(m, smem[e]);
        float s = 0.0f;
        for (int e = 0; e < ne; e++) {
            smem[e] = __expf(smem[e] - m);
            s += smem[e];
        }
        float inv = 1.0f / s;
        float tot = 0.0f;
        for (int j = 0; j < topk; j++) {
            float best = -1e30f;
            int bi = 0;
            for (int e = 0; e < ne; e++) {
                if (smem[e] > best) {
                    best = smem[e];
                    bi = e;
                }
            }
            idx_out[t * topk + j] = (u32)bi;
            w_out[t * topk + j] = best * inv;
            tot += best * inv;
            smem[bi] = -1e30f;
        }
        if (norm_topk && tot > 0.0f) {
            for (int j = 0; j < topk; j++) w_out[t * topk + j] /= tot;
        }
    }
}

#define GEN_ROUTER(NAME, QT)                                                                      \
    extern "C" __global__ void NAME(const unsigned char* gate, const bf16* x, int n, int ne,      \
                                    int h, int topk, int norm_topk, int gs, int row_data,        \
                                    int groups, u32* idx_out, float* w_out) {                     \
        moe_router_body<QT>(gate, x, n, ne, h, topk, norm_topk, gs, row_data, groups, idx_out,    \
                            w_out);                                                               \
    }
GEN_ROUTER(k_moe_router_q4, 4)
GEN_ROUTER(k_moe_router_q8, 8)
GEN_ROUTER(k_moe_router_bf16, 0)
GEN_ROUTER(k_moe_router_f32, 1)

// counting sort of the (token, expert) assignments: offsets[ne+1], sorted tokens/weights
extern "C" __global__ void k_moe_setup(const u32* idx, const float* w, int n, int topk, int ne,
                                       u32* offsets, u32* sorted_tok, float* sorted_w, u32* sorted_pos,
                                       u32* cursor, u32* sorted_expert) {
    __shared__ u32 cnt[512];
    for (int i = threadIdx.x; i < ne + 1; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (int a = threadIdx.x; a < n * topk; a += blockDim.x) atomicAdd(&cnt[idx[a]], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        u32 acc = 0;
        for (int e = 0; e < ne; e++) {
            offsets[e] = acc;
            cursor[e] = acc;
            acc += cnt[e];
        }
        offsets[ne] = acc;
    }
    __syncthreads();
    for (int a = threadIdx.x; a < n * topk; a += blockDim.x) {
        int e = (int)idx[a];
        u32 pos = atomicAdd(&cursor[e], 1u);
        int t = a / topk;
        sorted_tok[pos] = (u32)t;
        sorted_w[pos] = w[a];
        sorted_pos[a] = pos;
        sorted_expert[pos] = (u32)e;
    }
}

// ---------------------------------------------------------------------------
// Expert MLP, assignment-parallel.
//
// The previous version launched grid = (row_tiles, num_experts), i.e. 16 384 blocks
// for 256 experts x 512 intermediate/8 — but with a small batch almost every block
// exited immediately (its expert had no assignments). Now one block handles one
// (assignment, row tile) pair, so the grid is proportional to the real work.
// ---------------------------------------------------------------------------
template <int QT>
__device__ __forceinline__ void moe_gate_up_body(const unsigned char* W, const bf16* x, int ne,
                                                 const u32* sorted_tok, const u32* sorted_expert,
                                                 int assignments, int inter, int h, int gs,
                                                 int row_data, bf16* act) {
    int c = blockIdx.y;
    if (c >= assignments) return;
    int e = (int)sorted_expert[c];
    int t = (int)sorted_tok[c];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int groups = (h + gs - 1) / gs;
    size_t total_rows = (size_t)ne * 2 * inter;
    const bf16* scales_base = (const bf16*)(W + total_rows * row_data);
    size_t gate_row = (size_t)e * 2 * inter;
    const bf16* xr = x + (size_t)t * h;
    // Contiguous per-lane segments: a lane-strided walk over K made each warp read
    // only 16 bytes per iteration (12% of a cache line) and the expert MLP became
    // the single most expensive kernel of the decode step.
    const int seg = (h + 31) / 32;
    const int i0 = lane * seg;
    const int i1 = (i0 + seg) < h ? (i0 + seg) : h;
    for (int r = blockIdx.x * 8 + warp; r < inter; r += 8 * gridDim.x) {
        const unsigned char* wg = W + (gate_row + r) * row_data;
        const unsigned char* wu = W + (gate_row + inter + r) * row_data;
        const bf16* sg = scales_base + (gate_row + r) * groups;
        const bf16* su = scales_base + (gate_row + inter + r) * groups;
        float ag = 0.0f, au = 0.0f;
        for (int i = i0; i < i1; i++) {
            float xv = b2f(xr[i]);
            ag += dq_t<QT>(wg, sg, gs, i) * xv;
            au += dq_t<QT>(wu, su, gs, i) * xv;
        }
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) act[(size_t)c * inter + r] = f2b(silu_f(ag) * au);
    }
}

#define GEN_MOE(NAME, QT)                                                                          \
    extern "C" __global__ void NAME(const unsigned char* W, const bf16* x, int ne,                 \
                                    const u32* sorted_tok, const u32* sorted_expert,                \
                                    int assignments, int inter, int h, int gs, int row_data,       \
                                    bf16* act) {                                                   \
        moe_gate_up_body<QT>(W, x, ne, sorted_tok, sorted_expert, assignments, inter, h, gs,       \
                             row_data, act);                                                       \
    }
GEN_MOE(k_moe_gate_up_q4, 4)
GEN_MOE(k_moe_gate_up_q8, 8)
GEN_MOE(k_moe_gate_up_bf16, 0)

template <int QT>
__device__ __forceinline__ void moe_down_body(const unsigned char* W, const bf16* act,
                                              const float* sorted_w, int ne,
                                              const u32* sorted_expert, int assignments, int inter,
                                              int h, int gs, int row_data, bf16* out_part) {
    int c = blockIdx.y;
    if (c >= assignments) return;
    int e = (int)sorted_expert[c];
    float wgt = sorted_w[c];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int groups = (inter + gs - 1) / gs;
    const bf16* scales_base = (const bf16*)(W + (size_t)ne * h * row_data);
    const bf16* ar = act + (size_t)c * inter;
    const int seg = (inter + 31) / 32;
    const int i0 = lane * seg;
    const int i1 = (i0 + seg) < inter ? (i0 + seg) : inter;
    for (int m = blockIdx.x * 8 + warp; m < h; m += 8 * gridDim.x) {
        const unsigned char* wrow = W + (size_t)(e * h + m) * row_data;
        const bf16* srow = scales_base + (size_t)(e * h + m) * groups;
        float acc = 0.0f;
        for (int i = i0; i < i1; i++) acc += dq_t<QT>(wrow, srow, gs, i) * b2f(ar[i]);
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_part[(size_t)c * h + m] = f2b(acc * wgt);
    }
}

#define GEN_MOE_DOWN(NAME, QT)                                                                     \
    extern "C" __global__ void NAME(const unsigned char* W, const bf16* act, const float* sorted_w,  \
                                    int ne, const u32* sorted_expert, int assignments, int inter,   \
                                    int h, int gs, int row_data, bf16* out_part) {                  \
        moe_down_body<QT>(W, act, sorted_w, ne, sorted_expert, assignments, inter, h, gs,           \
                          row_data, out_part);                                                      \
    }
GEN_MOE_DOWN(k_moe_down_q4, 4)
GEN_MOE_DOWN(k_moe_down_q8, 8)
GEN_MOE_DOWN(k_moe_down_bf16, 0)

extern "C" __global__ void k_moe_combine(const bf16* out_part, const u32* sorted_pos, int n, int topk,
                                         int h, bf16* out) {
    int t = blockIdx.x;
    if (t >= n) return;
    bf16* dst = out + (size_t)t * h;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < topk; j++) {
            u32 pos = sorted_pos[t * topk + j];
            acc += b2f(out_part[(size_t)pos * h + c]);
        }
        dst[c] = f2b(acc);
    }
}

// sigmoid(shared_expert_gate @ x) per token
extern "C" __global__ void k_shared_gate(const bf16* w, const bf16* x, int n, int h, float* out) {
    int t = blockIdx.x;
    if (t >= n) return;
    const bf16* xr = x + (size_t)t * h;
    __shared__ float sacc;
    if (threadIdx.x == 0) sacc = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) acc += b2f(w[i]) * b2f(xr[i]);
    acc = warp_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) atomicAdd(&sacc, acc);
    __syncthreads();
    if (threadIdx.x == 0) out[t] = sigmoid_f(sacc);
}

// ===========================================================================
// Logits top-k
// ===========================================================================

extern "C" __global__ void k_topk_logits(const float* logits, int n, int vocab, int k, float* vals_out,
                                         u32* idx_out) {
    extern __shared__ float smem[];
    const int per_thread = 4;
    const int nthreads = blockDim.x;
    int cand = nthreads * per_thread;
    float* cvals = smem;                    // cand (max 4096)
    u32* cidx = (u32*)(smem + 4096);
    int row = blockIdx.x;
    if (row >= n) return;
    const float* lg = logits + (size_t)row * vocab;
    // each thread keeps its top-`per_thread` over a strided range
    float best[4];
    u32 bidx[4];
    for (int i = 0; i < per_thread; i++) {
        best[i] = -1e30f;
        bidx[i] = 0;
    }
    for (int i = threadIdx.x; i < vocab; i += nthreads) {
        float v = lg[i];
        if (v > best[per_thread - 1]) {
            // insertion
            int j = per_thread - 1;
            while (j > 0 && best[j - 1] < v) {
                best[j] = best[j - 1];
                bidx[j] = bidx[j - 1];
                j--;
            }
            best[j] = v;
            bidx[j] = (u32)i;
        }
    }
    for (int i = 0; i < per_thread; i++) {
        cvals[threadIdx.x * per_thread + i] = best[i];
        cidx[threadIdx.x * per_thread + i] = bidx[i];
    }
    __syncthreads();
    if (cand > k) {
        // partial bitonic sort of the candidate array (padded to a power of two below 8192)
        int pad = 1;
        while (pad < cand) pad <<= 1;
        for (int i = cand + threadIdx.x; i < pad; i += nthreads) {
            cvals[i] = -1e30f;
            cidx[i] = 0;
        }
        __syncthreads();
        // Standard XOR-partner bitonic network, ascending. Every partner index is
        // `i ^ stride < pad`, so the whole network stays inside the (pad) slots.
        for (int size = 2; size <= pad; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = threadIdx.x; i < pad; i += nthreads) {
                    int b = i ^ stride;
                    if (b <= i) continue;
                    bool up = ((i & size) == 0);
                    bool swap = up ? (cvals[i] > cvals[b]) : (cvals[i] < cvals[b]);
                    if (swap) {
                        float tv = cvals[i];
                        cvals[i] = cvals[b];
                        cvals[b] = tv;
                        u32 ti = cidx[i];
                        cidx[i] = cidx[b];
                        cidx[b] = ti;
                    }
                }
                __syncthreads();
            }
        }
        // ascending: the k largest sit at the tail (padding is -inf at the front)
        for (int i = threadIdx.x; i < k; i += nthreads) {
            vals_out[(size_t)row * k + i] = cvals[pad - 1 - i];
            idx_out[(size_t)row * k + i] = cidx[pad - 1 - i];
        }
    } else {
        for (int i = threadIdx.x; i < k; i += nthreads) {
            vals_out[(size_t)row * k + i] = cvals[i];
            idx_out[(size_t)row * k + i] = cidx[i];
        }
    }
}

// argmax (greedy sampling helper)
extern "C" __global__ void k_argmax(const float* logits, int n, int vocab, u32* out) {
    int row = blockIdx.x;
    if (row >= n) return;
    const float* lg = logits + (size_t)row * vocab;
    __shared__ float best_v[32];
    __shared__ u32 best_i[32];
    float bv = -1e30f;
    u32 bi = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = lg[i];
        if (v > bv) {
            bv = v;
            bi = (u32)i;
        }
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        u32 oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        best_v[warp] = bv;
        best_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = best_v[0];
        u32 mi = best_i[0];
        for (int i = 1; i < (blockDim.x >> 5); i++) {
            if (best_v[i] > mv) {
                mv = best_v[i];
                mi = best_i[i];
            }
        }
        out[row] = mi;
    }
}

// ---------------------------------------------------------------------------
// Vectorised int4 expert MLP (gs % 32 == 0).
//
// The scalar dequant path costs ~10 instructions per weight element, which made
// these kernels the dominant cost of a decode step (they ran at ~60 GB/s on a
// 1.8 TB/s card). Here each lane loads one uint4 (16 B = 32 nibbles) per step,
// so a warp reads 512 contiguous bytes and one f16 scale covers the whole chunk.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void dq32_q4(const unsigned char* row, const bf16* srow, int gs, int k0,
                                        float* out) {
    uint4 v = *(const uint4*)(row + (k0 >> 1));
    float s = f16_bits_to_f32_dev(((const unsigned short*)srow)[k0 / gs]);
    const unsigned* u = (const unsigned*)&v;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        unsigned word = u[w];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int n = (int)((word >> (4 * i)) & 0xF) - 8;
            out[w * 8 + i] = (float)n * s;
        }
    }
}

extern "C" __global__ void k_moe_gate_up_q4v(const unsigned char* W, const bf16* x, int ne,
                                             const u32* sorted_tok, const u32* sorted_expert,
                                             int assignments, int inter, int h, int gs, int row_data,
                                             bf16* act) {
    int c = blockIdx.y;
    if (c >= assignments) return;
    int e = (int)sorted_expert[c];
    int t = (int)sorted_tok[c];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int groups = (h + gs - 1) / gs;
    const bf16* scales_base = (const bf16*)(W + (size_t)ne * 2 * inter * row_data);
    size_t gate_row = (size_t)e * 2 * inter;
    const bf16* xr = x + (size_t)t * h;
    for (int r = blockIdx.x * 8 + warp; r < inter; r += 8 * gridDim.x) {
        const unsigned char* wg = W + (gate_row + r) * row_data;
        const unsigned char* wu = W + (gate_row + inter + r) * row_data;
        const bf16* sg = scales_base + (gate_row + r) * groups;
        const bf16* su = scales_base + (gate_row + inter + r) * groups;
        float ag = 0.0f, au = 0.0f;
        float dv[32];
        // Issue every 16-byte load of the row before using any of them: with only one
        // load in flight per lane the kernel is HBM-latency bound (~70 GB/s measured).
        uint4 vg[2], vu[2];
        float sgc[2], suc[2];
        int nchunk = 0;
#pragma unroll
        for (int c2 = 0; c2 < 2; c2++) {
            int k0 = c2 * 1024 + lane * 32;
            if (k0 < h) {
                vg[c2] = *(const uint4*)(wg + (k0 >> 1));
                vu[c2] = *(const uint4*)(wu + (k0 >> 1));
                sgc[c2] = f16_bits_to_f32_dev(((const unsigned short*)sg)[k0 / gs]);
                suc[c2] = f16_bits_to_f32_dev(((const unsigned short*)su)[k0 / gs]);
                nchunk = c2 + 1;
            }
        }
#pragma unroll
        for (int c2 = 0; c2 < 2; c2++) {
            if (c2 >= nchunk) break;
            int k0 = c2 * 1024 + lane * 32;
            const unsigned* g4 = (const unsigned*)&vg[c2];
            const unsigned* u4 = (const unsigned*)&vu[c2];
            float sgl = sgc[c2], sul = suc[c2];
#pragma unroll
            for (int w = 0; w < 4; w++) {
                unsigned gw = g4[w], uw = u4[w];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int gi = (int)((gw >> (4 * i)) & 0xF) - 8;
                    int ui = (int)((uw >> (4 * i)) & 0xF) - 8;
                    float xv = b2f(xr[k0 + w * 8 + i]);
                    ag += (float)gi * sgl * xv;
                    au += (float)ui * sul * xv;
                }
            }
        }
        (void)dv;
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) act[(size_t)c * inter + r] = f2b(silu_f(ag) * au);
    }
}

extern "C" __global__ void k_moe_down_q4v(const unsigned char* W, const bf16* act,
                                          const float* sorted_w, int ne, const u32* sorted_expert,
                                          int assignments, int inter, int h, int gs, int row_data,
                                          bf16* out_part) {
    int c = blockIdx.y;
    if (c >= assignments) return;
    int e = (int)sorted_expert[c];
    float wgt = sorted_w[c];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int groups = (inter + gs - 1) / gs;
    const bf16* scales_base = (const bf16*)(W + (size_t)ne * h * row_data);
    const bf16* ar = act + (size_t)c * inter;
    for (int m = blockIdx.x * 8 + warp; m < h; m += 8 * gridDim.x) {
        const unsigned char* wrow = W + (size_t)(e * h + m) * row_data;
        const bf16* srow = scales_base + (size_t)(e * h + m) * groups;
        float acc = 0.0f;
        float dv[32];
        for (int base = 0; base < inter; base += 1024) {
            int k0 = base + lane * 32;
            if (k0 >= inter) break;
            dq32_q4(wrow, srow, gs, k0, dv);
#pragma unroll
            for (int i = 0; i < 32; i++) acc += dv[i] * b2f(ar[k0 + i]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_part[(size_t)c * h + m] = f2b(acc * wgt);
    }
}

// ---------------------------------------------------------------------------
// Vectorised int4 GEMV, specialised per sequence tile.
//
// The generic gemv_body() always accumulates MAX_SEQ_TILE (8) tokens, so during
// single-stream decode it does 8x the useful work, and it dequantises one weight
// element per lane iteration (issue bound). This version (a) templates the token
// tile and the K chunk and (b) loads 32 nibbles (one uint4) per lane per step.
// ---------------------------------------------------------------------------
template <int OUT_F32, int SEQT, int KC>
__device__ __forceinline__ void gemv_q4v_body(const unsigned char* W, const bf16* x, void* outv,
                                              int rows, int cols, int n, int gs, int row_data,
                                              int groups) {
    __shared__ bf16 xs[SEQT][KC];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * SEQT;
    const int tn = min(SEQT, n - t0);
    if (tn <= 0) return;
    const unsigned char* wrow = nullptr;
    const bf16* srow = nullptr;
    if (row < rows) {
        wrow = W + (size_t)row * row_data;
        srow = (const bf16*)(W + (size_t)rows * row_data) + (size_t)row * groups;
    }
    float acc[SEQT];
#pragma unroll
    for (int i = 0; i < SEQT; i++) acc[i] = 0.0f;

    for (int kc = 0; kc < cols; kc += KC) {
        const int kend = min(KC, cols - kc);
        for (int idx = threadIdx.x; idx < tn * KC; idx += blockDim.x) {
            int t = idx / KC;
            int k = idx - t * KC;
            xs[t][k] = (k < kend) ? x[(size_t)(t0 + t) * cols + kc + k] : (bf16)0;
        }
        __syncthreads();
        if (row < rows) {
            float dv[32];
            // vectorised part: every lane owns 32 consecutive K elements
            const int nvec = (kend / 1024) * 1024;
            for (int base = 0; base < nvec; base += 1024) {
                int k0 = base + lane * 32;
                const uint4 wv = *(const uint4*)(wrow + ((kc + k0) >> 1));
                float sc = f16_bits_to_f32_dev(((const unsigned short*)srow)[(kc + k0) / gs]);
                const unsigned* u = (const unsigned*)&wv;
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    unsigned word = u[w];
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dv[w * 8 + i] = (float)((int)((word >> (4 * i)) & 0xF) - 8) * sc;
                }
#pragma unroll
                for (int t = 0; t < SEQT; t++) {
                    if (t >= tn) break;
#pragma unroll
                    for (int i = 0; i < 32; i++) acc[t] += dv[i] * b2f(xs[t][k0 + i]);
                }
            }
            // scalar tail (< 1024 remaining elements)
            for (int i = nvec + lane; i < kend; i += 32) {
                float w = dq_t<4>(wrow, srow, gs, kc + i);
                if (w != 0.0f) {
#pragma unroll
                    for (int t = 0; t < SEQT; t++) acc[t] += w * b2f(xs[t][i]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < SEQT; t++) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0 && row < rows) {
        for (int t = 0; t < tn; t++) {
            if (OUT_F32) ((float*)outv)[(size_t)(t0 + t) * rows + row] = acc[t];
            else ((bf16*)outv)[(size_t)(t0 + t) * rows + row] = f2b(acc[t]);
        }
    }
}

#define GEN_GEMV_Q4V(NAME, OUT_F32, SEQT, KC)                                                     \
    extern "C" __global__ void NAME(const unsigned char* W, const bf16* x, void* outv, int rows,   \
                                    int cols, int n, int gs, int row_data, int groups) {          \
        gemv_q4v_body<OUT_F32, SEQT, KC>(W, x, outv, rows, cols, n, gs, row_data, groups);        \
    }
GEN_GEMV_Q4V(k_gemv_q4_t1, 0, 1, 1024)
GEN_GEMV_Q4V(k_gemv_q4_t8, 0, 8, 512)
GEN_GEMV_Q4V(k_gemv_q4_t1_f32out, 1, 1, 1024)
GEN_GEMV_Q4V(k_gemv_q4_t8_f32out, 1, 8, 512)
