#include "nvfp4-split.cuh"

#include <algorithm>
#include <mutex>
#include <unordered_map>

bool ggml_cuda_nvfp4_split_enabled(int device) {
    static const bool env = [] {
        const char * s = getenv("GGML_CUDA_CUTLASS");
        return s != nullptr && atoi(s) != 0;
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    return env && (cc == GGML_CUDA_CC_BLACKWELL || cc == GGML_CUDA_CC_GB10);
}

bool ggml_cuda_nvfp4_split_candidate(const ggml_tensor * t) {
    return t->type == GGML_TYPE_NVFP4 && t->op == GGML_OP_NONE && t->view_src == nullptr && ggml_is_contiguous(t) &&
        t->ne[2] == 1 && t->ne[3] == 1 && t->ne[0] % 64 == 0 && t->ne[1] % 128 == 0 && t->ne[1] > 0;
}

static __global__ void k_nvfp4_split_pack(uint8_t * __restrict__ data, uint8_t * __restrict__ sf, const uint8_t * __restrict__ src,
        const int64_t offset, const int64_t size, const int64_t k) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    const int64_t bpr   = k / QK_NVFP4;
    const int64_t pos   = offset + i;
    const int64_t block = pos / (int64_t) sizeof(block_nvfp4);
    const int     f     = (int) (pos - block*(int64_t) sizeof(block_nvfp4));
    if (f < QK_NVFP4/QK_NVFP4_SUB) {
        const int64_t row = block / bpr;
        const int64_t kb  = block - row*bpr;
        sf[ggml_cuda_nvfp4_split_sf_row(row, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB + f] = src[i];
    } else {
        data[block*(QK_NVFP4/2) + f - QK_NVFP4/QK_NVFP4_SUB] = src[i];
    }
}

static __global__ void k_nvfp4_split_unpack(const uint8_t * __restrict__ data, const uint8_t * __restrict__ sf, uint8_t * __restrict__ dst,
        const int64_t offset, const int64_t size, const int64_t k) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    const int64_t bpr   = k / QK_NVFP4;
    const int64_t pos   = offset + i;
    const int64_t block = pos / (int64_t) sizeof(block_nvfp4);
    const int     f     = (int) (pos - block*(int64_t) sizeof(block_nvfp4));
    if (f < QK_NVFP4/QK_NVFP4_SUB) {
        const int64_t row = block / bpr;
        const int64_t kb  = block - row*bpr;
        dst[i] = sf[ggml_cuda_nvfp4_split_sf_row(row, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB + f];
    } else {
        dst[i] = data[block*(QK_NVFP4/2) + f - QK_NVFP4/QK_NVFP4_SUB];
    }
}

void ggml_cuda_nvfp4_split_pack(uint8_t * data, int64_t n, int64_t k, const uint8_t * src, size_t offset, size_t size, cudaStream_t stream) {
    if (size == 0) {
        return;
    }
    const int nth = 256;
    k_nvfp4_split_pack<<<(size + nth - 1)/nth, nth, 0, stream>>>(data, data + n*k/2, src, offset, size, k);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_nvfp4_split_unpack(const uint8_t * data, int64_t n, int64_t k, uint8_t * dst, size_t offset, size_t size, cudaStream_t stream) {
    if (size == 0) {
        return;
    }
    const int nth = 256;
    k_nvfp4_split_unpack<<<(size + nth - 1)/nth, nth, 0, stream>>>(data, data + n*k/2, dst, offset, size, k);
    CUDA_CHECK(cudaGetLastError());
}

// one thread per 16-byte chunk of the CUTLASS layout: rows r, r + 32, r + 64, r + 96 of a 128-row group, one 64-value block
static __global__ void k_nvfp4_split_sf_to_cutlass(const uint8_t * __restrict__ sf, uint8_t * __restrict__ sf_cutlass, const int64_t n, const int64_t k) {
    const int64_t bpr    = k / QK_NVFP4;
    const int64_t nchunk = n / 128 * bpr * 32;
    const int64_t i      = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nchunk) {
        return;
    }
    const int64_t r32 = i % 32;
    const int64_t kb  = (i / 32) % bpr;
    const int64_t g   = i / (32*bpr);
    const int64_t row = g*128 + r32;
    uint4 v;
    v.x = *(const uint32_t *) (sf + ggml_cuda_nvfp4_split_sf_row(row +  0, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB);
    v.y = *(const uint32_t *) (sf + ggml_cuda_nvfp4_split_sf_row(row + 32, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB);
    v.z = *(const uint32_t *) (sf + ggml_cuda_nvfp4_split_sf_row(row + 64, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB);
    v.w = *(const uint32_t *) (sf + ggml_cuda_nvfp4_split_sf_row(row + 96, k) + kb*GGML_CUDA_NVFP4_SPLIT_SF_KB);
    *(uint4 *) (sf_cutlass + ggml_cuda_nvfp4_cutlass_sf_index(row, kb, k)) = v;
}

void ggml_cuda_nvfp4_split_sf_to_cutlass(const uint8_t * sf, uint8_t * sf_cutlass, int64_t n, int64_t k, cudaStream_t stream) {
    GGML_ASSERT(n % 128 == 0 && k % QK_NVFP4 == 0);
    const int64_t nchunk = n / 128 * (k / QK_NVFP4) * 32;
    const int nth = 256;
    k_nvfp4_split_sf_to_cutlass<<<(nchunk + nth - 1)/nth, nth, 0, stream>>>(sf, sf_cutlass, n, k);
    CUDA_CHECK(cudaGetLastError());
}

// one staging buffer per stream; work on one stream is ordered, so a buffer is reused only after the previous chunk is done
static uint8_t * ggml_cuda_nvfp4_split_staging(cudaStream_t stream, size_t & size) {
    static std::mutex mutex;
    static std::unordered_map<cudaStream_t, uint8_t *> bufs;
    constexpr size_t staging_size = 32ull*1024*1024;
    std::lock_guard<std::mutex> lock(mutex);
    uint8_t *& buf = bufs[stream];
    if (buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&buf, staging_size));
    }
    size = staging_size;
    return buf;
}

void ggml_cuda_nvfp4_split_set(uint8_t * data, int64_t n, int64_t k, const void * host, size_t offset, size_t size, cudaStream_t stream) {
    size_t chunk;
    uint8_t * staging = ggml_cuda_nvfp4_split_staging(stream, chunk);
    for (size_t i = 0; i < size; i += chunk) {
        const size_t nb = std::min(chunk, size - i);
        CUDA_CHECK(cudaMemcpyAsync(staging, (const char *) host + i, nb, cudaMemcpyHostToDevice, stream));
        ggml_cuda_nvfp4_split_pack(data, n, k, staging, offset + i, nb, stream);
    }
}

void ggml_cuda_nvfp4_split_get(const uint8_t * data, int64_t n, int64_t k, void * host, size_t offset, size_t size, cudaStream_t stream) {
    size_t chunk;
    uint8_t * staging = ggml_cuda_nvfp4_split_staging(stream, chunk);
    for (size_t i = 0; i < size; i += chunk) {
        const size_t nb = std::min(chunk, size - i);
        ggml_cuda_nvfp4_split_unpack(data, n, k, staging, offset + i, nb, stream);
        CUDA_CHECK(cudaMemcpyAsync((char *) host + i, staging, nb, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

ggml_cuda_nvfp4_split_unpacked::ggml_cuda_nvfp4_split_unpacked(ggml_backend_cuda_context & ctx, const ggml_tensor * src) :
        buf(ctx.pool()), tensor(*src), root(src->view_src ? *src->view_src : *src) {
    const ggml_tensor * r = src->view_src ? src->view_src : src;
    GGML_ASSERT(ggml_cuda_nvfp4_split_sf(r) != nullptr);
    const size_t nbytes = ggml_nbytes(r);
    // MMVQ/MMQ may read up to MATRIX_ROW_PADDING values past the end of the last row
    const size_t padded = nbytes + ggml_row_size(r->type, MATRIX_ROW_PADDING);
    buf.alloc(padded);
    ggml_cuda_nvfp4_split_unpack((const uint8_t *) r->data, r->ne[1], r->ne[0], (uint8_t *) buf.get(), 0, nbytes, ctx.stream());
    CUDA_CHECK(cudaMemsetAsync(buf.get() + nbytes, 0, padded - nbytes, ctx.stream()));
    root.data     = buf.get();
    root.view_src = nullptr;
    root.extra    = nullptr;
    if (src->view_src) {
        tensor.data     = buf.get() + src->view_offs;
        tensor.view_src = &root;
    } else {
        tensor.data     = buf.get();
        tensor.view_src = nullptr;
    }
    tensor.extra = nullptr;
}
