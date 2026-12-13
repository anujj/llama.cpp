#pragma once

#include "common.cuh"

// Weight layouts of the CUDA backend.
//
// The default CUDA buffer type keeps block-scaled weights in the GGUF block layout (scale bytes, then value bytes, per block).
// The weight-layout buffer type keeps them in the split layout: every row holds the value bytes of all its blocks, then the
// scale bytes of all its blocks, in block order. A row has the same size and position as in the GGUF layout, so rows stay
// independent (views of whole rows, expert matrices and row splits work), and the value bytes of a row are contiguous and
// aligned, which is what vector loads, cp.async and the CUTLASS (TMA) GEMMs want.
// Weights are converted in set_tensor and converted back in get_tensor; only ops that declare support for the buffer type
// (MUL_MAT, MUL_MAT_ID) ever see split weights.

struct ggml_cuda_wl_desc {
    int qk;     // values per block, 0: no split layout for this type
    int sbytes; // scale bytes per block, at the start of the GGUF block
    int vbytes; // value bytes per block
};

static constexpr __host__ __device__ ggml_cuda_wl_desc ggml_cuda_wl_get_desc(ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3: return {QK_MXFP6, 1, QK_MXFP6*3/4};
        default:                   return {0, 0, 0};
    }
}

// rows must be a multiple of 512 values: 16-byte aligned rows and value runs of whole 16-byte chunks
#define GGML_CUDA_WL_ROW_ALIGN 512
// rows are converted in shared memory
#define GGML_CUDA_WL_MAX_ROW_BYTES (48*1024)

// whether t (or the tensor it views) is stored in the split layout
bool ggml_cuda_wl_is_split(const ggml_tensor * t);

// whether a tensor of this type and row length can be stored in the split layout
static inline bool ggml_cuda_wl_supported(ggml_type type, int64_t ne0) {
    const ggml_cuda_wl_desc desc = ggml_cuda_wl_get_desc(type);
    return desc.qk > 0 && ne0 % GGML_CUDA_WL_ROW_ALIGN == 0 && (ne0/desc.qk)*(desc.sbytes + desc.vbytes) <= GGML_CUDA_WL_MAX_ROW_BYTES;
}

// nrows contiguous rows of nbpr blocks from the GGUF layout to the split layout, in place
void ggml_cuda_wl_split_rows(ggml_type type, void * data, int64_t nrows, int64_t nbpr, cudaStream_t stream);

// nrows contiguous rows of nbpr blocks from the split layout back to the GGUF layout, from src to dst
void ggml_cuda_wl_unsplit_rows(ggml_type type, const void * src, void * dst, int64_t nrows, int64_t nbpr, cudaStream_t stream);

// Rows of a split weight to F32/F16/BF16 (cuBLAS fallback): ne00 values per row, rows (i01, i02, i03) at block strides s01, s02, s03.
template <typename dst_t>
void ggml_cuda_wl_dequantize_split(ggml_type type, const void * vx, dst_t * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

// pointers to the values and the scales of a row of the split layout
struct ggml_cuda_wl_row {
    const uint8_t * v;
    const uint8_t * s;
};

template <ggml_type type>
static __device__ __forceinline__ ggml_cuda_wl_row ggml_cuda_wl_split_row(const void * row_base, const int nbpr) {
    constexpr ggml_cuda_wl_desc desc = ggml_cuda_wl_get_desc(type);
    const uint8_t * p = (const uint8_t *) row_base;
    return {p, p + nbpr*desc.vbytes};
}
