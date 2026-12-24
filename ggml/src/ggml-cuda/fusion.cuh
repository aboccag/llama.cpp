#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// [TAG_FORK_REGIONS] two consecutive runs of nodes that do not depend on each other and are computed at the same time on two streams
// the marks are set in the flags of the nodes by graph_optimize, which also keeps all their tensors allocated until the end of the region
enum ggml_cuda_fork_flag {
    GGML_CUDA_FORK_FLAG_LANE0 = 1 << 28,
    GGML_CUDA_FORK_FLAG_LANE1 = 1 << 29,
    GGML_CUDA_FORK_FLAG_FIRST = 1 << 30, // first node of a region
};

static constexpr int GGML_CUDA_FORK_FLAG_LANES = GGML_CUDA_FORK_FLAG_LANE0 | GGML_CUDA_FORK_FLAG_LANE1;

// the last node of the region of node i, or i if it is not in a region
static inline int ggml_cuda_fork_region_last(const ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->flags & GGML_CUDA_FORK_FLAG_LANES) {
        while (i + 1 < cgraph->n_nodes && (cgraph->nodes[i + 1]->flags & GGML_CUDA_FORK_FLAG_LANES) &&
                !(cgraph->nodes[i + 1]->flags & GGML_CUDA_FORK_FLAG_FIRST)) {
            ++i;
        }
    }
    return i;
}

void ggml_cuda_fork_regions_mark(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the convert scratch of any producer, or nullptr. producers other than the MUL of ggml_cuda_convert_scratch:
//   the SILU of a SCALE -> SILU (ggml_cuda_try_fuse_scale_silu writes the rows)
//   an HC_PRE or a GLU with two inputs (their kernels write the rows)
//   the MUL of a UNARY -> MUL (ggml_cuda_op_unary_mul, ggml_cuda_try_fuse_rms_norm_gated)
static inline ggml_tensor * ggml_cuda_convert_scratch_any(const ggml_tensor * producer) {
    if (producer->op == GGML_OP_MUL) {
        return ggml_cuda_convert_scratch(producer);
    }
    if ((producer->op != GGML_OP_DSV4_HC_PRE && producer->op != GGML_OP_GLU && (producer->op != GGML_OP_UNARY || ggml_get_unary_op(producer) != GGML_UNARY_OP_SILU)) ||
            producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer);
    return scratch;
}

// [TAG_CONVERT_SCRATCH] where the kernel of the producer writes its q8_1 rows, or nullptr. the caller calls convert_scratch_set after the launch
ggml_tensor * ggml_cuda_convert_target(const ggml_backend_cuda_context & ctx, const ggml_tensor * producer);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);

// move MUL_MATs on one src1 together for MMVQ groups, return whether groups exist (called from graph_optimize)
bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);
