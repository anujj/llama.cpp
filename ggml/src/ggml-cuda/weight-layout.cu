#include "weight-layout.cuh"
#include "convert.cuh"

// One thread per GGUF block that overlaps the bytes [offset, offset + size) of the tensor.
// to_split: from the GGUF bytes in buf to the split tensor t, else from t to the GGUF bytes in buf.
template <int sbytes, int vbytes, bool to_split>
static __global__ void k_wl_convert(uint8_t * __restrict__ buf, uint8_t * __restrict__ t, const int64_t offset, const int64_t size,
        const int64_t nrows, const int64_t nbpr) {
    constexpr int bs = sbytes + vbytes;

    const int64_t b = offset/bs + (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (b*bs >= offset + size) {
        return;
    }
    const int64_t nbpm = nrows*nbpr; // blocks per matrix
    const int64_t m    = b / nbpm;
    const int64_t ib   = b - m*nbpm; // block in the matrix, row-major
    uint8_t * mat = t + m*nbpm*bs;
    uint8_t * sc  = mat + nbpm*vbytes + ib*sbytes;
    uint8_t * val = mat + ib*vbytes;

    const int64_t j0 = b*bs - offset; // block start in buf, can be negative for the first block
#pragma unroll
    for (int j = 0; j < bs; ++j) {
        if (j0 + j < 0 || j0 + j >= size) {
            continue;
        }
        uint8_t * p = j < sbytes ? sc + j : val + (j - sbytes);
        if (to_split) {
            *p = buf[j0 + j];
        } else {
            buf[j0 + j] = *p;
        }
    }
}

template <int sbytes, int vbytes, bool to_split>
static void wl_convert(const void * src, void * dst, const size_t offset, const size_t size, const int64_t nrows, const int64_t nbpr, cudaStream_t stream) {
    constexpr int bs = sbytes + vbytes;
    if (size == 0) {
        return;
    }
    const int64_t nblocks_buf = (int64_t) ((offset + size + bs - 1)/bs - offset/bs);
    const int     block_size  = 256;
    const dim3    num_blocks((nblocks_buf + block_size - 1) / block_size);
    if (to_split) {
        k_wl_convert<sbytes, vbytes, true><<<num_blocks, block_size, 0, stream>>>(
            (uint8_t *) const_cast<void *>(src), (uint8_t *) dst, offset, size, nrows, nbpr);
    } else {
        k_wl_convert<sbytes, vbytes, false><<<num_blocks, block_size, 0, stream>>>(
            (uint8_t *) dst, (uint8_t *) const_cast<void *>(src), offset, size, nrows, nbpr);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_wl_scatter(ggml_type type, const void * src, void * dst, size_t offset, size_t size, int64_t nrows, int64_t nbpr, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3:
            wl_convert<1, QK_MXFP6*3/4, true>(src, dst, offset, size, nrows, nbpr, stream);
            break;
        case GGML_TYPE_MXFP8_E4M3:
            wl_convert<1, QK_MXFP8_E4M3, true>(src, dst, offset, size, nrows, nbpr, stream);
            break;
        default:
            GGML_ABORT("%s: type %s has no split layout", __func__, ggml_type_name(type));
    }
}

void ggml_cuda_wl_gather(ggml_type type, const void * src, void * dst, size_t offset, size_t size, int64_t nrows, int64_t nbpr, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_MXFP6_E2M3:
            wl_convert<1, QK_MXFP6*3/4, false>(src, dst, offset, size, nrows, nbpr, stream);
            break;
        case GGML_TYPE_MXFP8_E4M3:
            wl_convert<1, QK_MXFP8_E4M3, false>(src, dst, offset, size, nrows, nbpr, stream);
            break;
        default:
            GGML_ABORT("%s: type %s has no split layout", __func__, ggml_type_name(type));
    }
}

// 4 values per thread, rows (i01, i02, i03) of a split MXFP6 weight
template <typename dst_t>
static __global__ void k_wl_dequantize_split_mxfp6(const uint8_t * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne0203, const uint3 ne02, const int64_t s02, const int64_t s03) {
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

            const uint8_t * mat = vx + (i03*s03 + i02*s02)*sizeof(block_mxfp6_e2m3);
            const ggml_cuda_wl_row row = ggml_cuda_wl_split_row<GGML_TYPE_MXFP6_E2M3>(mat, ne01, nbpr, i01);
            const uint8_t * q = row.v + c*(QK_MXFP6*3/4) + 3*g;
            const float     d = ggml_cuda_e8m0_to_fp32(row.s[c]) * 0.125f;
            const uint32_t  u = q[0] | (q[1] << 8) | (q[2] << 16);

            dst_t * yr = y + (i0203*ne01 + i01)*ne00 + i00;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                yr[l] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp6_e2m3[(u >> (6*l)) & 0x3F]);
            }
        }
    }
}

// 16 values per thread (one block half), rows (i01, i02, i03) of a split MXFP8 weight
template <typename dst_t>
static __global__ void k_wl_dequantize_split_mxfp8(const uint8_t * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne0203, const uint3 ne02, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 16*((int64_t) blockDim.x*blockIdx.x + threadIdx.x);
    if (i00 >= ne00) {
        return;
    }
    const int nbpr = ne00 / QK_MXFP8_E4M3;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t) i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const uint8_t * mat = vx + (i03*s03 + i02*s02)*sizeof(block_mxfp8_e4m3);
            const ggml_cuda_wl_row row = ggml_cuda_wl_split_row<GGML_TYPE_MXFP8_E4M3>(mat, ne01, nbpr, i01);
            const float d = ggml_cuda_e8m0_to_fp32(row.s[i00 / QK_MXFP8_E4M3]);
            const int4  q = *(const int4 *) (row.v + i00);
            const int   qi[4] = {q.x, q.y, q.z, q.w};

            __align__(16) dst_t v[16];
#pragma unroll
            for (int l = 0; l < 16; ++l) {
                v[l] = ggml_cuda_cast<dst_t>(d * ggml_cuda_f8_e4m3_to_fp32((qi[l/4] >> (8*(l % 4))) & 0xFF));
            }
            int4 * yr = (int4 *) (y + (i0203*ne01 + i01)*ne00 + i00);
#pragma unroll
            for (int l = 0; l < (int) (16*sizeof(dst_t)/sizeof(int4)); ++l) {
                yr[l] = ((const int4 *) v)[l];
            }
        }
    }
}

template <typename dst_t>
void ggml_cuda_wl_dequantize_split(ggml_type type, const void * vx, dst_t * y, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
        int64_t s02, int64_t s03, cudaStream_t stream) {
    GGML_ASSERT(type == GGML_TYPE_MXFP6_E2M3 || type == GGML_TYPE_MXFP8_E4M3);
    GGML_ASSERT(ne00 % 32 == 0);
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const int block_size = 256;
    const dim3 num_blocks((ne00/4 + block_size - 1) / block_size, (int) std::min(ne01, (int64_t) 65535), (int) std::min(ne0203, (int64_t) 65535));
    if (type == GGML_TYPE_MXFP8_E4M3) {
        const dim3 num_blocks_mxfp8((ne00/16 + block_size - 1) / block_size, num_blocks.y, num_blocks.z);
        k_wl_dequantize_split_mxfp8<<<num_blocks_mxfp8, block_size, 0, stream>>>((const uint8_t *) vx, y, ne00, ne01, ne0203, ne02_fdv, s02, s03);
    } else {
        k_wl_dequantize_split_mxfp6<<<num_blocks, block_size, 0, stream>>>((const uint8_t *) vx, y, ne00, ne01, ne0203, ne02_fdv, s02, s03);
    }
    CUDA_CHECK(cudaGetLastError());
}

template void ggml_cuda_wl_dequantize_split<float>(ggml_type, const void *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
template void ggml_cuda_wl_dequantize_split<half>(ggml_type, const void *, half *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
template void ggml_cuda_wl_dequantize_split<nv_bfloat16>(ggml_type, const void *, nv_bfloat16 *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t);
