#pragma once

#include "common.cuh"

// CUTLASS NVFP4 GEMMs for large batches (GGML_CUDA_CUTLASS build option + GGML_CUDA_CUTLASS=1), weights in the split layout of
// nvfp4-split.cuh. Activations use the same NVFP4 quantization as MMQ's W4A4 path.

// false if the MUL_MAT wants 8-bit activations (CUTLASS quantizes them to 4 bits, like MMQ's W4A4 path)
bool ggml_cuda_cutlass_prec_ok(const ggml_tensor * mul_mat);

bool ggml_cuda_cutlass_debug();

// smallest batch (src1 columns) that uses CUTLASS
int ggml_cuda_cutlass_min_batch();

// true if the CUTLASS path can be used for this matrix multiplication (src0 2D split NVFP4, F32/BF16 src1, F32 dst)
bool ggml_cuda_cutlass_supports_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

// dst = (src0 * src1) * scale, scale (optional) is the 1-element NVFP4 weight scale
void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * scale, ggml_tensor * dst);

// fused FFN: dst = down * swiglu(gate * x, up * x), with the NVFP4 weight scales of the three matrices (each optional)
bool ggml_cuda_cutlass_supports_ffn(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, const ggml_tensor * x,
        const ggml_tensor * dst);
void ggml_cuda_cutlass_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_scale, const ggml_tensor * up_scale, const ggml_tensor * down_scale,
        const ggml_tensor * x, ggml_tensor * dst);
