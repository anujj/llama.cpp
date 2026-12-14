#include "mmv-mxfp8.cuh"
#include "unary.cuh"
#include "weight-layout.cuh"

// the 2 E4M3 values in the low 16 bits of q, exact
static __device__ __forceinline__ float2 mmv_mxfp8_e4m3x2_to_float2(const int q) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q & 0xFFFF), __NV_E4M3);
    return __half22float2(*(const half2 *) &h);
#else
    return make_float2(ggml_cuda_f8_e4m3_to_fp32(q & 0xFF), ggml_cuda_f8_e4m3_to_fp32((q >> 8) & 0xFF));
#endif // defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

// 16 E4M3 values of one row from value k and the scale of their block.
// split: values and scales of the row in the split layout; else row is the first block of the row in the GGUF layout.
template <bool split>
static __device__ __forceinline__ void mmv_mxfp8_load(const uint8_t * row_v, const uint8_t * row_s, const int k, float (&x)[16], float & d) {
    int q[4];
    if constexpr (split) {
        const int4 v = *(const int4 *) (row_v + k);
        q[0] = v.x;
        q[1] = v.y;
        q[2] = v.z;
        q[3] = v.w;
        d = ggml_cuda_e8m0_to_fp32(row_s[k/QK_MXFP8_E4M3]);
    } else {
        // GGUF blocks are 33 bytes long, the values are not aligned
        const block_mxfp8_e4m3 * b = (const block_mxfp8_e4m3 *) row_v + k/QK_MXFP8_E4M3;
        const uint8_t * p = (const uint8_t *) b->qs + k % QK_MXFP8_E4M3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = p[4*i] | (p[4*i + 1] << 8) | (p[4*i + 2] << 16) | (p[4*i + 3] << 24);
        }
        d = ggml_cuda_e8m0_to_fp32(b->e);
        GGML_UNUSED(row_s);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 lo = mmv_mxfp8_e4m3x2_to_float2(q[i]);
        const float2 hi = mmv_mxfp8_e4m3x2_to_float2(q[i] >> 16);
        x[4*i + 0] = lo.x;
        x[4*i + 1] = lo.y;
        x[4*i + 2] = hi.x;
        x[4*i + 3] = hi.y;
    }
}

static __device__ __forceinline__ float mmv_mxfp8_dot16(const float (&x)[16], const float4 * y) {
    const float4 y0 = y[0];
    const float4 y1 = y[1];
    const float4 y2 = y[2];
    const float4 y3 = y[3];
    float sum = x[0]*y0.x;
    sum = fmaf(x[ 1], y0.y, sum);
    sum = fmaf(x[ 2], y0.z, sum);
    sum = fmaf(x[ 3], y0.w, sum);
    sum = fmaf(x[ 4], y1.x, sum);
    sum = fmaf(x[ 5], y1.y, sum);
    sum = fmaf(x[ 6], y1.z, sum);
    sum = fmaf(x[ 7], y1.w, sum);
    sum = fmaf(x[ 8], y2.x, sum);
    sum = fmaf(x[ 9], y2.y, sum);
    sum = fmaf(x[10], y2.z, sum);
    sum = fmaf(x[11], y2.w, sum);
    sum = fmaf(x[12], y3.x, sum);
    sum = fmaf(x[13], y3.y, sum);
    sum = fmaf(x[14], y3.z, sum);
    sum = fmaf(x[15], y3.w, sum);
    return sum;
}

// Each thread takes 16 values of rows_per_block rows per step, the nwarps warps of a CUDA block split the row length.
// has_fusion: the gate rows of fusion.gate too, then dst = x row * GLU(gate row), only with ncols_dst == 1.
template <int ncols_dst, int rows_per_block, int nwarps, bool split, bool has_fusion>
static __global__ void mul_mat_vec_mxfp8(
        const uint8_t * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, const ggml_cuda_mm_fusion_args_device fusion,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const uint3 channel_ratio, const int64_t stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int64_t stride_sample_x, const int stride_sample_y, const int stride_sample_dst) {
    static_assert(!has_fusion || ncols_dst == 1, "the fusion is only for one src1 column");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nthreads  = nwarps*warp_size;

    const int tid         = threadIdx.y*warp_size + threadIdx.x;
    const int row0        = blockIdx.x*rows_per_block;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int channel_x   = fastdiv((uint32_t) channel_dst, channel_ratio);
    const int sample_x    = fastdiv((uint32_t) sample_dst,  sample_ratio);
    const int nbpr        = ncols_x/QK_MXFP8_E4M3;

    const int64_t offset_x = sample_x*stride_sample_x + channel_x*stride_channel_x;
    y   += sample_dst*stride_sample_y   + channel_dst*stride_channel_y;
    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;

    // rows past the end read the first row of the block and are not written
    const uint8_t * row_v[rows_per_block];
    const uint8_t * row_s[rows_per_block];
    [[maybe_unused]] const uint8_t * gate_v[rows_per_block];
    [[maybe_unused]] const uint8_t * gate_s[rows_per_block];
#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
        const int row = row0 + r < nrows_x ? row0 + r : row0;
        if constexpr (split) {
            const ggml_cuda_wl_row xr = ggml_cuda_wl_split_row<GGML_TYPE_MXFP8_E4M3>(x + offset_x, nrows_x, nbpr, row);
            row_v[r] = xr.v;
            row_s[r] = xr.s;
        } else {
            row_v[r] = x + offset_x + (int64_t) row*stride_row_x;
            row_s[r] = nullptr;
        }
        if constexpr (has_fusion) {
            const uint8_t * g = (const uint8_t *) fusion.gate;
            if constexpr (split) {
                const ggml_cuda_wl_row gr = ggml_cuda_wl_split_row<GGML_TYPE_MXFP8_E4M3>(g + offset_x, nrows_x, nbpr, row);
                gate_v[r] = gr.v;
                gate_s[r] = gr.s;
            } else {
                gate_v[r] = g + offset_x + (int64_t) row*stride_row_x;
                gate_s[r] = nullptr;
            }
        }
    }

    float sum[ncols_dst][rows_per_block] = {{0.0f}};
    [[maybe_unused]] float sum_gate[rows_per_block] = {0.0f};

    ggml_cuda_pdl_sync();

    for (int k = 16*tid; k < ncols_x; k += 16*nthreads) {
        float xv[rows_per_block][16];
        float xd[rows_per_block];
#pragma unroll
        for (int r = 0; r < rows_per_block; ++r) {
            mmv_mxfp8_load<split>(row_v[r], row_s[r], k, xv[r], xd[r]);
        }
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const float4 * yc = (const float4 *) (y + c*stride_col_y + k);
#pragma unroll
            for (int r = 0; r < rows_per_block; ++r) {
                sum[c][r] = fmaf(mmv_mxfp8_dot16(xv[r], yc), xd[r], sum[c][r]);
            }
        }
        if constexpr (has_fusion) {
            const float4 * yc = (const float4 *) (y + k);
#pragma unroll
            for (int r = 0; r < rows_per_block; ++r) {
                mmv_mxfp8_load<split>(gate_v[r], gate_s[r], k, xv[r], xd[r]);
                sum_gate[r] = fmaf(mmv_mxfp8_dot16(xv[r], yc), xd[r], sum_gate[r]);
            }
        }
    }

    __shared__ float tmp_shared[nwarps > 1 ? nwarps - 1 : 1][ncols_dst][rows_per_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[has_fusion && nwarps > 1 ? nwarps - 1 : 1][rows_per_block][warp_size];
    if constexpr (nwarps > 1) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int r = 0; r < rows_per_block; ++r) {
#pragma unroll
                for (int c = 0; c < ncols_dst; ++c) {
                    tmp_shared[threadIdx.y - 1][c][r][threadIdx.x] = sum[c][r];
                }
                if constexpr (has_fusion) {
                    tmp_shared_gate[threadIdx.y - 1][r][threadIdx.x] = sum_gate[r];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int l = 0; l < nwarps - 1; ++l) {
#pragma unroll
            for (int r = 0; r < rows_per_block; ++r) {
#pragma unroll
                for (int c = 0; c < ncols_dst; ++c) {
                    sum[c][r] += tmp_shared[l][c][r][threadIdx.x];
                }
                if constexpr (has_fusion) {
                    sum_gate[r] += tmp_shared_gate[l][r][threadIdx.x];
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_block; ++r) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            sum[c][r] = warp_reduce_sum<warp_size>(sum[c][r]);
        }
        if constexpr (has_fusion) {
            sum_gate[r] = warp_reduce_sum<warp_size>(sum_gate[r]);
        }
    }

    ggml_cuda_pdl_lc();

    if (threadIdx.x >= rows_per_block || row0 + (int) threadIdx.x >= nrows_x) {
        return;
    }
    const int r   = threadIdx.x;
    const int row = row0 + r;

    // the lane of row r picks sum[c][r] without dynamic register indexing
    float value[ncols_dst];
    [[maybe_unused]] float gate_value = 0.0f;
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        value[c] = sum[c][0];
#pragma unroll
        for (int rr = 1; rr < rows_per_block; ++rr) {
            value[c] = r == rr ? sum[c][rr] : value[c];
        }
    }
    if constexpr (has_fusion) {
        gate_value = sum_gate[0];
#pragma unroll
        for (int rr = 1; rr < rows_per_block; ++rr) {
            gate_value = r == rr ? sum_gate[rr] : gate_value;
        }
        const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;
        if (fusion.x_bias) {
            value[0] += ((const float *) fusion.x_bias)[offset_dst + row];
        }
        if (fusion.gate_bias) {
            gate_value += ((const float *) fusion.gate_bias)[offset_dst + row];
        }
        switch (fusion.glu_op) {
            case GGML_GLU_OP_SWIGLU:
                value[0] *= ggml_cuda_op_silu_single(gate_value);
                break;
            case GGML_GLU_OP_GEGLU:
                value[0] *= ggml_cuda_op_gelu_single(gate_value);
                break;
            case GGML_GLU_OP_SWIGLU_OAI:
                value[0] = ggml_cuda_op_swiglu_oai_single(gate_value, value[0]);
                break;
            case GGML_GLU_OP_SWIGLU_CLAMP:
                value[0] = ggml_cuda_op_swiglu_clamp_single(gate_value, value[0], fusion.glu_limit);
                break;
            default:
                break;
        }
    }
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        dst[c*stride_col_dst + row] = value[c];
    }
}

struct mmv_mxfp8_args {
    const uint8_t * x;
    const float * y;
    float * dst;
    ggml_cuda_mm_fusion_args_device fusion;
    int ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst;
    uint3 channel_ratio;
    int64_t stride_channel_x;
    int stride_channel_y, stride_channel_dst;
    uint3 sample_ratio;
    int64_t stride_sample_x;
    int stride_sample_y, stride_sample_dst;
    int nchannels_dst, nsamples_dst;
};

template <int ncols_dst, int rows_per_block, int nwarps, bool split, bool has_fusion>
static void launch_mul_mat_vec_mxfp8(const mmv_mxfp8_args & a, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const dim3 block_nums((a.nrows_x + rows_per_block - 1)/rows_per_block, a.nchannels_dst, a.nsamples_dst);
    const dim3 block_dims(warp_size, nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_mxfp8<ncols_dst, rows_per_block, nwarps, split, has_fusion>, launch_params,
        a.x, a.y, a.dst, a.fusion, a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_col_y, a.stride_col_dst,
        a.channel_ratio, a.stride_channel_x, a.stride_channel_y, a.stride_channel_dst,
        a.sample_ratio, a.stride_sample_x, a.stride_sample_y, a.stride_sample_dst);
}

// warps per CUDA block: at least one step of 16 values per thread
template <int ncols_dst, int rows_per_block, bool split, bool has_fusion>
static void mul_mat_vec_mxfp8_switch_nwarps(const mmv_mxfp8_args & a, cudaStream_t stream) {
    if (a.ncols_x >= 2048) {
        launch_mul_mat_vec_mxfp8<ncols_dst, rows_per_block, 4, split, has_fusion>(a, stream);
    } else if (a.ncols_x >= 1024) {
        launch_mul_mat_vec_mxfp8<ncols_dst, rows_per_block, 2, split, has_fusion>(a, stream);
    } else {
        launch_mul_mat_vec_mxfp8<ncols_dst, rows_per_block, 1, split, has_fusion>(a, stream);
    }
}

template <int ncols_dst, bool split, bool has_fusion>
static void mul_mat_vec_mxfp8_switch_rows(const mmv_mxfp8_args & a, cudaStream_t stream) {
    // 2 rows per CUDA block for several src1 columns or short rows, as for MMVQ
    if (ncols_dst > 1 || a.ncols_x <= 1024) {
        mul_mat_vec_mxfp8_switch_nwarps<ncols_dst, 2, split, has_fusion>(a, stream);
    } else {
        mul_mat_vec_mxfp8_switch_nwarps<ncols_dst, 1, split, has_fusion>(a, stream);
    }
}

template <bool split>
static void mul_mat_vec_mxfp8_switch_ncols(const mmv_mxfp8_args & a, const int ncols_dst, const bool has_fusion, cudaStream_t stream) {
    if (has_fusion) {
        GGML_ASSERT(ncols_dst == 1);
        mul_mat_vec_mxfp8_switch_rows<1, split, true>(a, stream);
        return;
    }
    switch (ncols_dst) {
        case 1: mul_mat_vec_mxfp8_switch_rows<1, split, false>(a, stream); break;
        case 2: mul_mat_vec_mxfp8_switch_rows<2, split, false>(a, stream); break;
        case 3: mul_mat_vec_mxfp8_switch_rows<3, split, false>(a, stream); break;
        case 4: mul_mat_vec_mxfp8_switch_rows<4, split, false>(a, stream); break;
        case 5: mul_mat_vec_mxfp8_switch_rows<5, split, false>(a, stream); break;
        case 6: mul_mat_vec_mxfp8_switch_rows<6, split, false>(a, stream); break;
        case 7: mul_mat_vec_mxfp8_switch_rows<7, split, false>(a, stream); break;
        case 8: mul_mat_vec_mxfp8_switch_rows<8, split, false>(a, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_should_use_mmv_mxfp8(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_MXFP8_E4M3 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[1] > MMV_MXFP8_MAX_BATCH || src0->nb[0] != ggml_type_size(src0->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // 16 F32 src1 values per vector load
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || src1->nb[2] % 16 != 0 || src1->nb[3] % 16 != 0 ||
            (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    return src1->ne[2] % src0->ne[2] == 0 && src1->ne[3] % src0->ne[3] == 0;
}

void ggml_cuda_mul_mat_vec_mxfp8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(ggml_cuda_should_use_mmv_mxfp8(src0, src1, dst));
    GGML_TENSOR_BINARY_OP_LOCALS;

    const bool split = ggml_cuda_wl_is_split(src0);

    mmv_mxfp8_args a;
    a.x                  = (const uint8_t *) src0->data;
    a.y                  = (const float *) src1->data;
    a.dst                = (float *) dst->data;
    a.ncols_x            = ne00;
    a.nrows_x            = ne01;
    a.stride_row_x       = nb01;
    a.stride_col_y       = nb11/sizeof(float);
    a.stride_col_dst     = nb1/sizeof(float);
    a.channel_ratio      = init_fastdiv_values(ne12/ne02);
    a.stride_channel_x   = nb02;
    a.stride_channel_y   = nb12/sizeof(float);
    a.stride_channel_dst = nb2/sizeof(float);
    a.sample_ratio       = init_fastdiv_values(ne13/ne03);
    a.stride_sample_x    = nb03;
    a.stride_sample_y    = nb13/sizeof(float);
    a.stride_sample_dst  = nb3/sizeof(float);
    a.nchannels_dst      = ne12;
    a.nsamples_dst       = ne13;

    const bool has_fusion = fusion && fusion->gate;
    if (has_fusion) {
        GGML_ASSERT(fusion->gate->type == GGML_TYPE_MXFP8_E4M3 && ggml_are_same_shape(fusion->gate, src0) &&
            ggml_are_same_stride(fusion->gate, src0) && ggml_cuda_wl_is_split(fusion->gate) == split);
        GGML_ASSERT(fusion->x_scale == nullptr && fusion->gate_scale == nullptr);
        a.fusion.gate      = fusion->gate->data;
        a.fusion.x_bias    = fusion->x_bias    ? fusion->x_bias->data    : nullptr;
        a.fusion.gate_bias = fusion->gate_bias ? fusion->gate_bias->data : nullptr;
        a.fusion.glu_op    = fusion->glu_op;
        a.fusion.glu_limit = fusion->glu_limit;
    }

    GGML_ASSERT(!has_fusion || ne11 == 1);
    cudaStream_t stream = ctx.stream();
    for (int64_t c0 = 0; c0 < ne11; c0 += MMV_MXFP8_MAX_COLS) {
        mmv_mxfp8_args ac = a;
        ac.y   += c0*a.stride_col_y;
        ac.dst += c0*a.stride_col_dst;
        const int ncols = std::min<int64_t>(MMV_MXFP8_MAX_COLS, ne11 - c0);
        if (split) {
            mul_mat_vec_mxfp8_switch_ncols<true>(ac, ncols, has_fusion, stream);
        } else {
            mul_mat_vec_mxfp8_switch_ncols<false>(ac, ncols, has_fusion, stream);
        }
    }
}
