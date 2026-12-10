#pragma once

#include "common.cuh"

// Split NVFP4 layout, same size as the block_nvfp4 rows it replaces:
//   data: the qs bytes of every block, row by row (N x K/2 bytes, ggml nibble order),
//   sf:   right after data, the UE4M3 scales row by row (N x K/16 bytes).
// Used with GGML_CUDA_CUTLASS for 2D NVFP4 weights with N % 128 == 0 and K % 64 == 0: CUTLASS reads the data directly,
// the scales are copied into its 128x4 swizzled layout for each GEMM.

// offset of the 4 scales of 64-value block kb of a row: ggml_cuda_nvfp4_split_sf_row(row, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB
#define GGML_CUDA_NVFP4_SPLIT_SF_KB 4
static __host__ __device__ __forceinline__ int64_t ggml_cuda_nvfp4_split_sf_row(const int64_t row, const int64_t k) {
    return row * (k / QK_NVFP4_SUB);
}

// offset of the 4 scales of 64-value block kb of a row in CUTLASS's SM1xx scale layout (128x4 atoms, K-fastest)
static __host__ __device__ __forceinline__ int64_t ggml_cuda_nvfp4_cutlass_sf_index(const int64_t row, const int64_t kb, const int64_t k) {
    return ((row / 128) * (k / 64) + kb) * 512 + (row % 32) * 16 + (row % 128 / 32) * 4;
}

// scales of a split tensor (n x k) to the CUTLASS layout, sf_cutlass holds n*k/16 bytes
void ggml_cuda_nvfp4_split_sf_to_cutlass(const uint8_t * sf, uint8_t * sf_cutlass, int64_t n, int64_t k, cudaStream_t stream);

bool ggml_cuda_nvfp4_split_enabled(int device);
bool ggml_cuda_nvfp4_split_candidate(const ggml_tensor * tensor);

// scale array of a tensor in the split layout, nullptr for any other tensor (also for views of split tensors)
const uint8_t * ggml_cuda_nvfp4_split_sf(const ggml_tensor * tensor);
// true if tensor or the tensor it views is in the split layout
bool ggml_cuda_nvfp4_split_any(const ggml_tensor * tensor);

// byte range [offset, offset + size) of the block_nvfp4 image of a split tensor (n rows, k columns), src/dst in device memory
void ggml_cuda_nvfp4_split_pack(uint8_t * data, int64_t n, int64_t k, const uint8_t * src, size_t offset, size_t size, cudaStream_t stream);
void ggml_cuda_nvfp4_split_unpack(const uint8_t * data, int64_t n, int64_t k, uint8_t * dst, size_t offset, size_t size, cudaStream_t stream);

// host <-> split tensor through a device staging buffer, stream ordered
void ggml_cuda_nvfp4_split_set(uint8_t * data, int64_t n, int64_t k, const void * host, size_t offset, size_t size, cudaStream_t stream);
void ggml_cuda_nvfp4_split_get(const uint8_t * data, int64_t n, int64_t k, void * host, size_t offset, size_t size, cudaStream_t stream);

// a temporary copy of a split tensor (or of a view of one) in the block_nvfp4 layout
struct ggml_cuda_nvfp4_split_unpacked {
    ggml_cuda_pool_alloc<char> buf;
    ggml_tensor tensor;
    ggml_tensor root;

    ggml_cuda_nvfp4_split_unpacked(ggml_backend_cuda_context & ctx, const ggml_tensor * src);
    const ggml_tensor * get() const { return &tensor; }
};
