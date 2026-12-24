#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

struct argmax_part {
    float   val;
    int32_t col; // -1: no value
};

// the first column wins between equal values
static __device__ __forceinline__ void argmax_combine(argmax_part & a, const float val, const int32_t col) {
    if (col >= 0 && (a.col < 0 || val > a.val || (val == a.val && col < a.col))) {
        a.val = val;
        a.col = col;
    }
}

template <int block_size>
static __device__ __forceinline__ argmax_part argmax_block_reduce(argmax_part best) {
    static_assert(block_size % WARP_SIZE == 0 && block_size/WARP_SIZE <= WARP_SIZE, "at most one value per warp in the second step");
    __shared__ argmax_part shared[block_size/WARP_SIZE];
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float   val = ggml_cuda_shfl_xor(best.val, offset, WARP_SIZE);
        const int32_t col = ggml_cuda_shfl_xor(best.col, offset, WARP_SIZE);
        argmax_combine(best, val, col);
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        shared[threadIdx.x/WARP_SIZE] = best;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 1; i < block_size/WARP_SIZE; ++i) {
            argmax_combine(best, shared[i].val, shared[i].col);
        }
    }
    return best;
}

// long rows: many blocks scan one part of a row each, then one block per row reduces the parts
template <int block_size>
static __global__ void argmax_parts_f32(const float * __restrict__ x, argmax_part * __restrict__ parts, const int32_t ncols, const int32_t part_cols, const int64_t s01) {
    const int64_t row   = blockIdx.y;
    const float * rowx  = x + row*s01;
    const int32_t begin = blockIdx.x*part_cols;
    const int32_t end   = min(begin + part_cols, ncols);

    argmax_part best = { -INFINITY, -1 };
    for (int32_t col = begin + threadIdx.x; col < end; col += block_size) {
        const float val = rowx[col];
        // NaN is never the maximum
        if (val > best.val || (best.col < 0 && val == best.val)) {
            best.val = val;
            best.col = col;
        }
    }
    best = argmax_block_reduce<block_size>(best);
    if (threadIdx.x == 0) {
        parts[row*gridDim.x + blockIdx.x] = best;
    }
}

template <int block_size>
static __global__ void argmax_reduce_parts(const argmax_part * __restrict__ parts, int32_t * __restrict__ dst, const int32_t n_parts) {
    argmax_part best = { -INFINITY, -1 };
    for (int32_t i = threadIdx.x; i < n_parts; i += block_size) {
        const argmax_part p = parts[(int64_t) blockIdx.x*n_parts + i];
        argmax_combine(best, p.val, p.col);
    }
    best = argmax_block_reduce<block_size>(best);
    if (threadIdx.x == 0) {
        dst[blockIdx.x] = best.col;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    constexpr int64_t part_min = 1024;
    if (ne00 >= 16*part_min && ne00 <= INT32_MAX/2 && src0->nb[0] == sizeof(float) && nrows <= UINT16_MAX) {
        constexpr int block_size = 256;
        const int64_t n_parts   = std::min<int64_t>(ne00/part_min, 128);
        const int64_t part_cols = GGML_PAD((ne00 + n_parts - 1)/n_parts, block_size);
        ggml_cuda_pool_alloc<argmax_part> parts(ctx.pool(), n_parts*nrows);

        argmax_parts_f32<block_size><<<dim3(n_parts, nrows, 1), block_size, 0, stream>>>(
            src0_d, parts.get(), ne00, part_cols, src0->nb[1]/sizeof(float));
        argmax_reduce_parts<WARP_SIZE*4><<<nrows, WARP_SIZE*4, 0, stream>>>(parts.get(), dst_d, n_parts);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}
