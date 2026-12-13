#include "weight-layout.cuh"
#include "convert.cuh"

// block c of a row: from the GGUF block layout (scales then values) to the split layout (values of the row, then its scales), or back
template <int sbytes, int vbytes, bool to_split>
static __device__ __forceinline__ void wl_move_block(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, const int c, const int nbpr) {
    constexpr int bs = sbytes + vbytes;

    const int iblk = c*bs;
    const int ival = c*vbytes;
    const int isc  = nbpr*vbytes + c*sbytes;

#pragma unroll
    for (int i = 0; i < sbytes; ++i) {
        if (to_split) {
            dst[isc + i] = src[iblk + i];
        } else {
            dst[iblk + i] = src[isc + i];
        }
    }
#pragma unroll
    for (int i = 0; i < vbytes; ++i) {
        if (to_split) {
            dst[ival + i] = src[iblk + sbytes + i];
        } else {
            dst[iblk + sbytes + i] = src[ival + i];
        }
    }
}

// in place, one CUDA block per row: the row is first copied to shared memory
template <int sbytes, int vbytes>
static __global__ void k_wl_split_rows(uint8_t * __restrict__ data, const int nbpr) {
    extern __shared__ int4 wl_row_s[];
    const int row_size = nbpr*(sbytes + vbytes);
    uint8_t * row = data + (int64_t) blockIdx.x*row_size;

    for (int i = threadIdx.x; i < row_size/(int) sizeof(int4); i += blockDim.x) {
        wl_row_s[i] = ((const int4 *) row)[i];
    }
    __syncthreads();
    for (int c = threadIdx.x; c < nbpr; c += blockDim.x) {
        wl_move_block<sbytes, vbytes, true>((const uint8_t *) wl_row_s, row, c, nbpr);
    }
}

// one thread per block
template <int sbytes, int vbytes>
static __global__ void k_wl_unsplit_rows(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, const int64_t nblocks, const int nbpr) {
    const int64_t b = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nblocks) {
        return;
    }
    const int64_t r   = b / nbpr;
    const int     c   = b - r*nbpr;
    const int64_t row = r*nbpr*(sbytes + vbytes);
    wl_move_block<sbytes, vbytes, false>(src + row, dst + row, c, nbpr);
}

template <int sbytes, int vbytes>
static void wl_split_rows(void * data, const int64_t nrows, const int64_t nbpr, cudaStream_t stream) {
    const size_t row_size = nbpr*(sbytes + vbytes);
    GGML_ASSERT(row_size % sizeof(int4) == 0 && row_size <= GGML_CUDA_WL_MAX_ROW_BYTES);
    GGML_ASSERT((uintptr_t) data % sizeof(int4) == 0);
    if (nrows == 0) {
        return;
    }
    k_wl_split_rows<sbytes, vbytes><<<nrows, 256, row_size, stream>>>((uint8_t *) data, nbpr);
    CUDA_CHECK(cudaGetLastError());
}

template <int sbytes, int vbytes>
static void wl_unsplit_rows(const void * src, void * dst, const int64_t nrows, const int64_t nbpr, cudaStream_t stream) {
    const int64_t nblocks = nrows*nbpr;
    if (nblocks == 0) {
        return;
    }
    const int block_size = 256;
    k_wl_unsplit_rows<sbytes, vbytes><<<(nblocks + block_size - 1) / block_size, block_size, 0, stream>>>(
        (const uint8_t *) src, (uint8_t *) dst, nblocks, nbpr);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_wl_split_rows(ggml_type type, void * data, int64_t nrows, int64_t nbpr, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3:
            wl_split_rows<1, QK_MXFP6*3/4>(data, nrows, nbpr, stream);
            break;
        default:
            GGML_ABORT("%s: type %s has no split layout", __func__, ggml_type_name(type));
    }
}

void ggml_cuda_wl_unsplit_rows(ggml_type type, const void * src, void * dst, int64_t nrows, int64_t nbpr, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3:
            wl_unsplit_rows<1, QK_MXFP6*3/4>(src, dst, nrows, nbpr, stream);
            break;
        default:
            GGML_ABORT("%s: type %s has no split layout", __func__, ggml_type_name(type));
    }
}

// 4 values per thread, rows (i01, i02, i03) of a split MXFP6 weight
template <typename dst_t>
static __global__ void k_wl_dequantize_split_mxfp6(const uint8_t * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 4*((int64_t) blockDim.x*blockIdx.x + threadIdx.x);
    if (i00 >= ne00) {
        return;
    }
    const int nbpr = ne00 / QK_MXFP6;
    const int c    = i00 / QK_MXFP6;
    const int g    = (i00 % QK_MXFP6) / 4;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t) i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const uint8_t * row = vx + (i03*s03 + i02*s02 + i01*s01)*sizeof(block_mxfp6_e2m3);
            const uint8_t * q   = row + c*(QK_MXFP6*3/4) + 3*g;
            const float     d   = ggml_cuda_e8m0_to_fp32(row[nbpr*(QK_MXFP6*3/4) + c]) * 0.125f;
            const uint32_t  u   = q[0] | (q[1] << 8) | (q[2] << 16);

            dst_t * yr = y + (i0203*ne01 + i01)*ne00 + i00;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                yr[l] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp6_e2m3[(u >> (6*l)) & 0x3F]);
            }
        }
    }
}

template <typename dst_t>
void ggml_cuda_wl_dequantize_split(ggml_type type, const void * vx, dst_t * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream) {
    GGML_ASSERT(type == GGML_TYPE_MXFP6_E2M3);
    GGML_ASSERT(ne00 % QK_MXFP6 == 0);
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const int block_size = 256;
    const dim3 num_blocks((ne00/4 + block_size - 1) / block_size, (int) std::min(ne01, (int64_t) 65535), (int) std::min(ne0203, (int64_t) 65535));
    k_wl_dequantize_split_mxfp6<<<num_blocks, block_size, 0, stream>>>((const uint8_t *) vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
    CUDA_CHECK(cudaGetLastError());
}

template void ggml_cuda_wl_dequantize_split<float>(ggml_type, const void *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
template void ggml_cuda_wl_dequantize_split<half>(ggml_type, const void *, half *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
template void ggml_cuda_wl_dequantize_split<nv_bfloat16>(ggml_type, const void *, nv_bfloat16 *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
