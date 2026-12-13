#include "weight-layout.cuh"
#include "convert.cuh"

// One thread per block: move its scale and value bytes between the GGUF block layout and the split layout of its row.
template <int sbytes, int vbytes, bool to_split>
static __global__ void k_wl_convert(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, const int64_t nblocks, const int nbpr) {
    const int64_t b = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (b >= nblocks) {
        return;
    }
    constexpr int bs = sbytes + vbytes;

    const int64_t r   = b / nbpr;
    const int     c   = b - r*nbpr;
    const int64_t row = r*nbpr*bs;

    const int64_t iblk = b*bs;                           // block layout: scales then values
    const int64_t ival = row + (int64_t) c*vbytes;        // split layout: values of the row ...
    const int64_t isc  = row + (int64_t) nbpr*vbytes + c*sbytes; // ... then its scales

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

template <int sbytes, int vbytes>
static void wl_convert_rows(bool to_split, void * data, int64_t nrows, int64_t nbpr, void * tmp, int64_t rows_per_chunk, cudaStream_t stream) {
    const size_t row_size = (size_t) nbpr*(sbytes + vbytes);
    for (int64_t r0 = 0; r0 < nrows; r0 += rows_per_chunk) {
        const int64_t nr = std::min(rows_per_chunk, nrows - r0);
        uint8_t * chunk = (uint8_t *) data + r0*row_size;
        CUDA_CHECK(cudaMemcpyAsync(tmp, chunk, nr*row_size, cudaMemcpyDeviceToDevice, stream));
        const int64_t nblocks = nr*nbpr;
        const int block_size = 256;
        const int64_t nblk = (nblocks + block_size - 1) / block_size;
        if (to_split) {
            k_wl_convert<sbytes, vbytes, true><<<nblk, block_size, 0, stream>>>((const uint8_t *) tmp, chunk, nblocks, nbpr);
        } else {
            k_wl_convert<sbytes, vbytes, false><<<nblk, block_size, 0, stream>>>((const uint8_t *) tmp, chunk, nblocks, nbpr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

void ggml_cuda_wl_convert_rows(ggml_type type, bool to_split, void * data, int64_t nrows, int64_t nbpr,
        void * tmp, int64_t rows_per_chunk, cudaStream_t stream) {
    GGML_ASSERT(rows_per_chunk > 0);
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3:
            wl_convert_rows<1, QK_MXFP6*3/4>(to_split, data, nrows, nbpr, tmp, rows_per_chunk, stream);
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
