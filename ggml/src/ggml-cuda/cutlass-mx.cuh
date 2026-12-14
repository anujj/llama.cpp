#pragma once

#include "common.cuh"

// CUTLASS block-scaled GEMMs for large batches (GGML_CUDA_CUTLASS build option, off at run time with GGML_CUDA_CUTLASS=0):
// MX weights in the split layout of the weight-layout buffer type (weight-layout.cuh) times activations quantized to MXFP8.

// whether the CUTLASS kernels can run on the device: built in, sm_120 or sm_121, not turned off
bool ggml_cuda_cutlass_available(int device);

// whether a MUL_MAT goes to CUTLASS
bool ggml_cuda_cutlass_should_use_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// the scales of the 2D split weight w in the CUTLASS layout, to sf (GGML_PAD(w->ne[1], 128)*w->ne[0]/32 bytes)
void ggml_cuda_cutlass_retile_weight_scales(const ggml_tensor * w, void * sf, cudaStream_t stream);

void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// whether a MUL_MAT_ID goes to CUTLASS (one grouped GEMM over the experts)
bool ggml_cuda_cutlass_should_use_mul_mat_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

void ggml_cuda_cutlass_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst);

// A MUL_MAT_ID whose result only feeds the MoE weighted reduction: dst = sum over the slots of (result * expert_scale) * weights.
// The result of mmid is not written, the reduction reads the result columns in the order of the grouped GEMM.
// glu != nullptr: the src1 of mmid is this SwiGLU, which is computed in the quantization of src1 and not written.
void ggml_cuda_cutlass_mul_mat_id_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mmid,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst);
