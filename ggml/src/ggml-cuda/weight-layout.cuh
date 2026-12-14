#pragma once

#include "common.cuh"

// Weight layouts of the CUDA backend.
//
// The default CUDA buffer type keeps block-scaled weights in the GGUF block layout (scale bytes, then value bytes, per block).
// The weight-layout buffer type keeps them in the split layout: every matrix (the 2D slice i02, i03 of a tensor) holds the
// value bytes of all its rows, then the scale bytes of all its rows. Row r of a matrix with nrows rows of nbpr blocks has its
// values at r*nbpr*vbytes and its scales at nrows*nbpr*vbytes + r*nbpr*sbytes. A matrix has the same size and position as in
// the GGUF layout. The value rows are dense and aligned, which is what vector loads, cp.async and the CUTLASS (TMA) GEMMs want.
// Weights are converted in set_tensor and converted back in get_tensor; only ops that declare support for the buffer type
// (MUL_MAT, MUL_MAT_ID on whole tensors) ever see split weights.

struct ggml_cuda_wl_desc {
    int qk;     // values per block, 0: no split layout for this type
    int sbytes; // scale bytes per block, at the start of the GGUF block
    int vbytes; // value bytes per block
};

static constexpr __host__ __device__ ggml_cuda_wl_desc ggml_cuda_wl_get_desc(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3: return {QK_MXFP6, 1, QK_MXFP6*3/4};
        case GGML_TYPE_MXFP8_E4M3: return {QK_MXFP8_E4M3, 1, QK_MXFP8_E4M3};
        default:                   return {0, 0, 0};
    }
}

// values per row must be a multiple of this: MXFP6 rows of 512 values have 16-byte aligned value rows and scale rows,
// MXFP8 rows of 128 values have 16-byte aligned value rows (the MXFP8 kernels read the scale rows byte by byte)
static constexpr __host__ __device__ int ggml_cuda_wl_row_align(ggml_type type) {
    return type == GGML_TYPE_MXFP8_E4M3 ? 128 : 512;
}

// whether t (or the tensor it views) is stored in the split layout
bool ggml_cuda_wl_is_split(const ggml_tensor * t);

// whether a tensor of this type and row length can be stored in the split layout
static inline bool ggml_cuda_wl_supported(ggml_type type, int64_t ne0) {
    return ggml_cuda_wl_get_desc(type).qk > 0 && ne0 % ggml_cuda_wl_row_align(type) == 0;
}

// MXFP8 weights in the split layout (2D, at least 128 rows, with CUTLASS) also keep their scales in the CUTLASS layout after the
// tensor, written with the tensor: the scales for the CUTLASS GEMM without a re-tile per call. nullptr for other tensors and views.
const void * ggml_cuda_wl_tiled_scales(const ggml_tensor * t);

// the scales of the first matrix of t if t is stored in the split layout, else nullptr
static inline const char * ggml_cuda_wl_scales(const ggml_tensor * t) {
    if (!ggml_cuda_wl_is_split(t)) {
        return nullptr;
    }
    const ggml_cuda_wl_desc desc = ggml_cuda_wl_get_desc(t->type);
    return (const char *) t->data + t->ne[1]*(t->ne[0]/desc.qk)*desc.vbytes;
}

// The bytes [offset, offset + size) of a tensor in the GGUF layout, in src, to their places in the split layout of the tensor at dst.
// The matrices of the tensor have nrows rows of nbpr blocks.
void ggml_cuda_wl_scatter(ggml_type type, const void * src, void * dst, size_t offset, size_t size, int64_t nrows, int64_t nbpr, cudaStream_t stream);

// The reverse: the bytes [offset, offset + size) of the GGUF layout of the split tensor at src, to dst.
void ggml_cuda_wl_gather(ggml_type type, const void * src, void * dst, size_t offset, size_t size, int64_t nrows, int64_t nbpr, cudaStream_t stream);

// A split weight to F32/F16/BF16 (cuBLAS fallback): matrices of ne01 rows of ne00 values, matrix (i02, i03) at the block offset i02*s02 + i03*s03.
template <typename dst_t>
void ggml_cuda_wl_dequantize_split(ggml_type type, const void * vx, dst_t * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s02, int64_t s03, cudaStream_t stream);

// pointers to the values and the scales of row r of a split matrix with nrows rows of nbpr blocks
struct ggml_cuda_wl_row {
    const uint8_t * v;
    const uint8_t * s;
};

template <ggml_type type>
static __device__ __forceinline__ ggml_cuda_wl_row ggml_cuda_wl_split_row(const void * matrix, const int nrows, const int nbpr, const int r) {
    constexpr ggml_cuda_wl_desc desc = ggml_cuda_wl_get_desc(type);
    const uint8_t * p = (const uint8_t *) matrix;
    return {p + (int64_t) r*nbpr*desc.vbytes, p + (int64_t) nrows*nbpr*desc.vbytes + (int64_t) r*nbpr*desc.sbytes};
}
