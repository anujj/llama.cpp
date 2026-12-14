#pragma once

#include "common.cuh"

// MXFP8 (E4M3 values, E8M0 scale per 32) times an F32 src1 with up to MMV_MXFP8_MAX_COLS columns per launch:
// the E4M3 values are decoded in registers, the products and the per-block scales are in FP32.
// Larger batches take several launches (up to MMV_MXFP8_MAX_BATCH columns), the dispatch uses one launch only.
#define MMV_MXFP8_MAX_COLS  8
#define MMV_MXFP8_MAX_BATCH 8

bool ggml_cuda_should_use_mmv_mxfp8(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// fusion: optional gate (and biases) with a GLU, as for MMVF and MMVQ
void ggml_cuda_mul_mat_vec_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);
