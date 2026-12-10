#include "cutlass-nvfp4.cuh"
#include "nvfp4-split.cuh"
#include "unary.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

// the activations are quantized to 4 bits, as in MMQ: not for MUL_MATs that request 8-bit activations or with GGML_CUDA_MMQ_PREC=q8
bool ggml_cuda_cutlass_prec_ok(const ggml_tensor * mul_mat) {
    static const bool force_q8 = [] {
        const char * s = getenv("GGML_CUDA_MMQ_PREC");
        return s != nullptr && (strcmp(s, "q8") == 0 || strcmp(s, "Q8") == 0);
    }();
    return !force_q8 && ggml_prec_get_src(mul_mat, 1) != GGML_PREC_Q8;
}

bool ggml_cuda_cutlass_debug() {
    static const bool v = getenv("GGML_CUDA_CUTLASS_DEBUG") != nullptr;
    return v;
}

int ggml_cuda_cutlass_min_batch() {
    static const int v = [] {
        const char * s = getenv("GGML_CUDA_CUTLASS_MIN_BATCH");
        return s ? atoi(s) : 128;
    }();
    return v;
}

#ifdef GGML_CUDA_CUTLASS

#include <cuda.h>
#include "cutlass/nvfp4-gemm-types.cuh"
#include "cutlass/util/packed_stride.hpp"

extern "C" const unsigned char ggml_cuda_cutlass_nvfp4_cubin[];
extern "C" const size_t        ggml_cuda_cutlass_nvfp4_cubin_size;

namespace {

struct cutlass_module {
    CUmodule   mod  = nullptr;
    CUfunction f32  = nullptr;
    CUfunction bf16 = nullptr;
};

enum cutlass_out { CUTLASS_OUT_F32, CUTLASS_OUT_BF16 };

} // namespace

static const cutlass_module & ggml_cuda_cutlass_get_module(int device) {
    static std::mutex     mutex;
    static cutlass_module mods[GGML_CUDA_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mutex);
    cutlass_module & m = mods[device];
    if (m.mod == nullptr) {
        ggml_cuda_set_device(device);
        // cuModuleLoadData wants an aligned image (a fatbin with sm_120a and sm_121a code)
        std::vector<uint64_t> image((ggml_cuda_cutlass_nvfp4_cubin_size + 7) / 8);
        memcpy(image.data(), ggml_cuda_cutlass_nvfp4_cubin, ggml_cuda_cutlass_nvfp4_cubin_size);
        CU_CHECK(cuModuleLoadData(&m.mod, image.data()));
        CU_CHECK(cuModuleGetFunction(&m.f32,  m.mod, "ggml_cutlass_nvfp4_f32"));
        CU_CHECK(cuModuleGetFunction(&m.bf16, m.mod, "ggml_cutlass_nvfp4_bf16"));
        CU_CHECK(cuFuncSetAttribute(m.f32,  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_nvfp4::GemmF32::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.bf16, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_nvfp4::GemmBF16::Kernel::SharedStorageSize));
    }
    return m;
}

// D (m x n, column-major) = A (m x k) * B (n x k)^T * scale[n]; a_sf and b_sf in the CUTLASS scale layout.
// l > 1: l GEMMs in one launch, batch i of A at a + i*a_batch_bytes, of scale at scale + i*scale_batch,
// B, its scales, a_sf and D packed batch after batch.
template <class G>
static void ggml_cuda_cutlass_gemm_launch(CUfunction f, const void * a, int64_t a_batch_bytes, const void * a_sf, const void * b, const void * b_sf,
        const float * scale, int64_t scale_batch, void * d, int m, int n, int k, int l, int device, cudaStream_t stream) {
    using namespace cute;
    using Kern    = typename G::Kernel;
    using StrideA = typename Kern::StrideA;
    using StrideB = typename Kern::StrideB;
    using StrideC = typename Kern::StrideC;
    using StrideD = typename Kern::StrideD;
    using Cfg     = typename Kern::CollectiveMainloop::Sm1xxBlkScaledConfig;

    typename Kern::Arguments args;
    args.mode          = cutlass::gemm::GemmUniversalMode::kGemm;
    StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, l});
    if (l > 1) {
        get<2>(stride_a) = a_batch_bytes * 2; // in e2m1 values
    }
    args.problem_shape = {m, n, k, l};
    args.mainloop = {
        (const typename G::ElementA::DataType *) a, stride_a,
        (const typename G::ElementB::DataType *) b, cutlass::make_cute_packed_stride(StrideB{}, {n, k, l}),
        (const typename G::ElementA::ScaleFactorType *) a_sf, Cfg::tile_atom_to_shape_SFA(make_shape(m, n, k, l)),
        (const typename G::ElementB::ScaleFactorType *) b_sf, Cfg::tile_atom_to_shape_SFB(make_shape(m, n, k, l))};
    typename Kern::CollectiveEpilogue::FusionCallbacks::Arguments fusion_args{{}, {scale, 0.0f, {_0{}, _1{}, scale_batch}}, {}};
    args.epilogue = {fusion_args, nullptr, cutlass::make_cute_packed_stride(StrideC{}, {m, n, l}),
        (typename G::ElementD *) d, cutlass::make_cute_packed_stride(StrideD{}, {m, n, l})};
    args.hw_info.device_id = device;
    args.hw_info.sm_count  = ggml_cuda_info().devices[device].nsm;

    GGML_ASSERT(Kern::can_implement(args));
    GGML_ASSERT(Kern::get_workspace_size(args) == 0);
    typename Kern::Params params = Kern::to_underlying_arguments(args, nullptr);

    const dim3 grid  = Kern::get_grid_shape(params);
    const dim3 block = Kern::get_block_shape();
    void * kargs[] = { &params };
    CU_CHECK(cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, Kern::SharedStorageSize, (CUstream) stream, kargs, nullptr));
}

static void ggml_cuda_cutlass_gemm(cutlass_out out, const void * a, const void * a_sf, const void * b, const void * b_sf,
        const float * scale, void * d, int64_t m, int64_t n, int64_t k, cudaStream_t stream,
        int l = 1, int64_t a_batch_bytes = 0, int64_t scale_batch = 0) {
    const int device = ggml_cuda_get_device();
    const cutlass_module & mod = ggml_cuda_cutlass_get_module(device);
    if (out == CUTLASS_OUT_F32) {
        ggml_cuda_cutlass_gemm_launch<ggml_cutlass_nvfp4::GemmF32>(mod.f32, a, a_batch_bytes, a_sf, b, b_sf, scale, scale_batch, d, m, n, k, l, device, stream);
    } else {
        ggml_cuda_cutlass_gemm_launch<ggml_cutlass_nvfp4::GemmBF16>(mod.bf16, a, a_batch_bytes, a_sf, b, b_sf, scale, scale_batch, d, m, n, k, l, device, stream);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Activation quantization: the math of quantize_mmq_nvfp4 (per-row float scale, UE4M3 scale per 16 values chosen by error),
// written as the CUTLASS B operand: rows of k/2 bytes in ggml nibble order and the scales in the CUTLASS layout.

#define CUTLASS_QUANTIZE_BLOCK_SIZE 128

template <typename src_t>
static __device__ __forceinline__ void cutlass_load8(const src_t * __restrict__ p, float * v) {
    if constexpr (std::is_same_v<src_t, float>) {
        const float4 a = ((const float4 *) p)[0];
        const float4 b = ((const float4 *) p)[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        const uint4 u = *(const uint4 *) p;
        const nv_bfloat162 * h = (const nv_bfloat162 *) &u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(h[j]);
            v[2*j + 0] = f.x;
            v[2*j + 1] = f.y;
        }
    }
}

// 8 activations at i; with swiglu silu(x) * x_up
template <typename src_t, bool swiglu>
static __device__ __forceinline__ void cutlass_load8_act(const src_t * __restrict__ x, const src_t * __restrict__ x_up, const int i, float * v) {
    cutlass_load8(x + i, v);
    if constexpr (swiglu) {
        float u[8];
        cutlass_load8(x_up + i, u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = ggml_cuda_op_silu_single(v[j]) * u[j];
        }
    }
}

#if defined(BLACKWELL_MMA_AVAILABLE)
static __device__ __forceinline__ float cutlass_nvfp4_scale_error(
        const float vals[QK_NVFP4_SUB], const float inv_col_scale, const float inv_scale, const float scale) {
    const float scale_dequant = 2.0f * scale;
    float err = 0.0f;

#pragma unroll
    for (int k = 0; k < QK_NVFP4_SUB; k += 4) {
        const float v0 = vals[k + 0] * inv_col_scale;
        const float v1 = vals[k + 1] * inv_col_scale;
        const float v2 = vals[k + 2] * inv_col_scale;
        const float v3 = vals[k + 3] * inv_col_scale;

        const __nv_fp4x4_e2m1 q(make_float4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale));
        const __nv_fp4x4_storage_t q_storage = q.__x;
        const __nv_fp4x2_storage_t q_lo = static_cast<__nv_fp4x2_storage_t>(q_storage);
        const __nv_fp4x2_storage_t q_hi = static_cast<__nv_fp4x2_storage_t>(q_storage >> 8U);

        const __half2_raw hraw2_lo = __nv_cvt_fp4x2_to_halfraw2(q_lo, __NV_E2M1);
        const __half2_raw hraw2_hi = __nv_cvt_fp4x2_to_halfraw2(q_hi, __NV_E2M1);
        const float2 dq_lo = __half22float2(static_cast<__half2>(hraw2_lo));
        const float2 dq_hi = __half22float2(static_cast<__half2>(hraw2_hi));

        const float err0 = fabsf(v0) - fabsf(dq_lo.x) * scale_dequant;
        const float err1 = fabsf(v1) - fabsf(dq_lo.y) * scale_dequant;
        const float err2 = fabsf(v2) - fabsf(dq_hi.x) * scale_dequant;
        const float err3 = fabsf(v3) - fabsf(dq_hi.y) * scale_dequant;

        err = fmaf(err0, err0, err);
        err = fmaf(err1, err1, err);
        err = fmaf(err2, err2, err);
        err = fmaf(err3, err3, err);
    }

    return err;
}
#endif // defined(BLACKWELL_MMA_AVAILABLE)

// one block per row, each thread keeps spt 16-value sub-blocks in registers so the row is read once;
// v0/v1 = row scale times the weight scales s0/s1 (optional); q_copy/sf_copy > 0: also write a second copy at that offset
template <typename src_t, bool swiglu, int spt>
__launch_bounds__(1024, 1)
static __global__ void k_quantize_nvfp4_cutlass(
        const src_t * __restrict__ x, const src_t * __restrict__ x_up, const int64_t stride_row,
        uint8_t * __restrict__ q, uint8_t * __restrict__ sf, const int64_t q_copy, const int64_t sf_copy,
        float * __restrict__ v0, float * __restrict__ v1, const float * __restrict__ s0, const float * __restrict__ s1, const int k) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    const int64_t row  = blockIdx.x;
    const int     nsub = k / QK_NVFP4_SUB;
    const src_t * xr = x + row*stride_row;
    const src_t * ur = swiglu ? x_up + row*stride_row : nullptr;

    float vals[spt][QK_NVFP4_SUB];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < spt; ++j) {
        const int isb = j*blockDim.x + threadIdx.x;
        if (isb < nsub) {
            cutlass_load8_act<src_t, swiglu>(xr, ur, isb*QK_NVFP4_SUB + 0, vals[j] + 0);
            cutlass_load8_act<src_t, swiglu>(xr, ur, isb*QK_NVFP4_SUB + 8, vals[j] + 8);
        } else {
#pragma unroll
            for (int i = 0; i < QK_NVFP4_SUB; ++i) {
                vals[j][i] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < QK_NVFP4_SUB; ++i) {
            amax = fmaxf(amax, fabsf(vals[j][i]));
        }
    }
    amax = warp_reduce_max<WARP_SIZE>(amax);

    __shared__ float warp_amax[1024 / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0) {
        warp_amax[warp] = amax;
    }
    __syncthreads();
    if (warp == 0) {
        amax = lane < int(blockDim.x / WARP_SIZE) ? warp_amax[lane] : 0.0f;
        amax = warp_reduce_max<WARP_SIZE>(amax);
        if (lane == 0) {
            const float row_scale = amax / (6.0f * 448.0f);
            warp_amax[0] = row_scale;
            v0[row] = row_scale * (s0 ? *s0 : 1.0f);
            if (v1) {
                v1[row] = row_scale * (s1 ? *s1 : 1.0f);
            }
        }
    }
    __syncthreads();

    const float row_scale     = warp_amax[0];
    const float inv_col_scale = row_scale > 0.0f ? 1.0f / row_scale : 0.0f;

#pragma unroll
    for (int j = 0; j < spt; ++j) {
        const int isb = j*blockDim.x + threadIdx.x;
        if (isb >= nsub) {
            continue;
        }
        const float * v = vals[j];

        float amax_sub = 0.0f;
#pragma unroll
        for (int i = 0; i < QK_NVFP4_SUB; ++i) {
            amax_sub = fmaxf(amax_sub, fabsf(v[i] * inv_col_scale));
        }

        static constexpr int test_offsets[5] = { 0, -1, 1, -2, 2 };
        const int first_fp8_code = (int) ggml_cuda_fp32_to_ue4m3(amax_sub / 6.0f);

        uint8_t fp8_code       = (uint8_t) first_fp8_code;
        float   subblock_scale = ggml_cuda_ue4m3_to_fp32(fp8_code);
        float   inv_scale_err  = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        float   best_err       = cutlass_nvfp4_scale_error(v, inv_col_scale, inv_scale_err, subblock_scale);

#pragma unroll
        for (int i = 1; i < 5; ++i) {
            const int test_code = first_fp8_code + test_offsets[i];
            if (test_code < 0 || test_code > 0x7e) {
                continue;
            }
            const float test_scale     = ggml_cuda_ue4m3_to_fp32((uint8_t) test_code);
            const float test_inv_scale = test_scale > 0.0f ? 0.5f / test_scale : 0.0f;
            const float cur_err        = cutlass_nvfp4_scale_error(v, inv_col_scale, test_inv_scale, test_scale);
            if (cur_err < best_err) {
                best_err       = cur_err;
                fp8_code       = (uint8_t) test_code;
                subblock_scale = test_scale;
            }
        }

        const float inv_scale = subblock_scale > 0.0f ? 0.5f / subblock_scale : 0.0f;
        const float sc = inv_col_scale * inv_scale;

        __nv_fp4x4_e2m1 q0_lo(make_float4(v[0] * sc, v[8]  * sc, v[1] * sc, v[9]  * sc));
        __nv_fp4x4_e2m1 q0_hi(make_float4(v[2] * sc, v[10] * sc, v[3] * sc, v[11] * sc));
        __nv_fp4x4_e2m1 q1_lo(make_float4(v[4] * sc, v[12] * sc, v[5] * sc, v[13] * sc));
        __nv_fp4x4_e2m1 q1_hi(make_float4(v[6] * sc, v[14] * sc, v[7] * sc, v[15] * sc));

        const char2 q0_lo_c = *reinterpret_cast<char2 *>(&q0_lo);
        const char2 q0_hi_c = *reinterpret_cast<char2 *>(&q0_hi);
        const char2 q1_lo_c = *reinterpret_cast<char2 *>(&q1_lo);
        const char2 q1_hi_c = *reinterpret_cast<char2 *>(&q1_hi);

        const uint32_t q0 = uint32_t(uint8_t(q0_lo_c.x)) | (uint32_t(uint8_t(q0_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q0_hi_c.x)) << 16) | (uint32_t(uint8_t(q0_hi_c.y)) << 24);
        const uint32_t q1 = uint32_t(uint8_t(q1_lo_c.x)) | (uint32_t(uint8_t(q1_lo_c.y)) <<  8) |
            (uint32_t(uint8_t(q1_hi_c.x)) << 16) | (uint32_t(uint8_t(q1_hi_c.y)) << 24);

        const int64_t iq  = row*(k/2) + isb*(QK_NVFP4_SUB/2);
        const int64_t isf = ggml_cuda_nvfp4_cutlass_sf_index(row, isb/4, k) + isb%4;
        *(uint2 *) (q + iq) = make_uint2(q0, q1);
        sf[isf] = fp8_code;
        if (q_copy) {
            *(uint2 *) (q + q_copy + iq) = make_uint2(q0, q1);
            sf[sf_copy + isf] = fp8_code;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_up, stride_row, q, sf, q_copy, sf_copy, v0, v1, s0, s1, k);
    NO_DEVICE_CODE;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

// NVFP4 B operand of n rows of k values: data, scales (rows padded to 128) and per-row scale vectors.
// With two_scales the buffers hold two copies of data and scales (one per batch of a batched GEMM) and two scale vectors.
struct cutlass_b_operand {
    ggml_cuda_pool_alloc<uint8_t> q;
    ggml_cuda_pool_alloc<uint8_t> sf;
    ggml_cuda_pool_alloc<float>   v;
    int64_t q_size;
    int64_t sf_size;
    int64_t v_size;

    cutlass_b_operand(ggml_cuda_pool & pool, int64_t n, int64_t k, bool two_scales) : q(pool), sf(pool), v(pool) {
        const int nb = two_scales ? 2 : 1;
        q_size  = n*k/2;
        sf_size = GGML_PAD(n, 128)*k/QK_NVFP4_SUB;
        v_size  = GGML_PAD(n, 4);
        q.alloc(nb*q_size);
        sf.alloc(nb*sf_size);
        v.alloc(nb*v_size);
    }
    float * v0() { return v.get(); }
    float * v1() { return v.get() + v_size; }
};

template <typename src_t, bool swiglu>
static void cutlass_quantize(const void * x, const void * x_up, int64_t stride_row, int64_t n, int64_t k, uint8_t * q, uint8_t * sf,
        int64_t q_copy, int64_t sf_copy, float * v0, float * v1, const float * s0, const float * s1, cudaStream_t stream) {
    const int64_t nsub = k / QK_NVFP4_SUB;
    if (nsub <= 2*1024) {
        const int nth = (int) GGML_PAD((nsub + 1)/2, WARP_SIZE);
        k_quantize_nvfp4_cutlass<src_t, swiglu, 2><<<n, nth, 0, stream>>>(
            (const src_t *) x, (const src_t *) x_up, stride_row, q, sf, q_copy, sf_copy, v0, v1, s0, s1, (int) k);
    } else {
        GGML_ASSERT(nsub <= 4*1024);
        const int nth = (int) GGML_PAD((nsub + 3)/4, WARP_SIZE);
        k_quantize_nvfp4_cutlass<src_t, swiglu, 4><<<n, nth, 0, stream>>>(
            (const src_t *) x, (const src_t *) x_up, stride_row, q, sf, q_copy, sf_copy, v0, v1, s0, s1, (int) k);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void cutlass_quantize_src1(const ggml_tensor * src1, uint8_t * q, uint8_t * sf, int64_t q_copy, int64_t sf_copy,
        float * v0, float * v1, const float * s0, const float * s1, cudaStream_t stream) {
    const int64_t stride_row = src1->nb[1] / ggml_type_size(src1->type);
    if (src1->type == GGML_TYPE_F32) {
        cutlass_quantize<float, false>(src1->data, nullptr, stride_row, src1->ne[1], src1->ne[0], q, sf, q_copy, sf_copy, v0, v1, s0, s1, stream);
    } else {
        cutlass_quantize<nv_bfloat16, false>(src1->data, nullptr, stride_row, src1->ne[1], src1->ne[0], q, sf, q_copy, sf_copy, v0, v1, s0, s1, stream);
    }
}

static bool cutlass_src1_ok(const ggml_tensor * src1) {
    return (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && src1->nb[0] == ggml_type_size(src1->type) &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && (src1->nb[1] % 16) == 0 && ggml_cuda_is_aligned(src1, 16) &&
        src1->ne[1] >= ggml_cuda_cutlass_min_batch();
}

static bool cutlass_scale_ok(const ggml_tensor * scale) {
    return scale == nullptr || (scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1);
}

bool ggml_cuda_cutlass_supports_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    static const char * skip = getenv("GGML_CUDA_CUTLASS_SKIP");
    if (skip && strstr(src0->name, skip)) {
        return false;
    }
    // small weights (e.g. attention K/V) are faster with MMQ
    static const int64_t min_rows = getenv("GGML_CUDA_CUTLASS_MIN_ROWS") ? atoll(getenv("GGML_CUDA_CUTLASS_MIN_ROWS")) : 2048;
    return ggml_cuda_nvfp4_split_sf(src0) != nullptr && src0->ne[1] >= min_rows && cutlass_src1_ok(src1) && src1->ne[0] == src0->ne[0] &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && cutlass_scale_ok(ggml_get_src_scale(dst, 0)) && ggml_cuda_cutlass_prec_ok(dst);
}

void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * scale, ggml_tensor * dst) {
    if (ggml_cuda_cutlass_debug()) {
        GGML_LOG_INFO("%s: %s [%lld x %lld] x %lld, prec_src1 %d, scale %s\n", __func__, src0->name, (long long) src0->ne[1],
            (long long) src0->ne[0], (long long) src1->ne[1], (int) ggml_prec_get_src(dst, 1), scale ? "yes" : "no");
    }
    cudaStream_t stream = ctx.stream();
    const int64_t m = src0->ne[1];
    const int64_t k = src0->ne[0];
    const int64_t n = src1->ne[1];

    cutlass_b_operand b(ctx.pool(), n, k, false);
    cutlass_quantize_src1(src1, b.q.get(), b.sf.get(), 0, 0, b.v0(), nullptr, scale ? (const float *) scale->data : nullptr, nullptr, stream);

    ggml_cuda_pool_alloc<uint8_t> a_sf(ctx.pool(), m*k/QK_NVFP4_SUB);
    ggml_cuda_nvfp4_split_sf_to_cutlass(ggml_cuda_nvfp4_split_sf(src0), a_sf.get(), m, k, stream);

    ggml_cuda_cutlass_gemm(CUTLASS_OUT_F32, src0->data, a_sf.get(), b.q.get(), b.sf.get(), b.v0(), dst->data, m, n, k, stream);
}

bool ggml_cuda_cutlass_supports_ffn(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, const ggml_tensor * x,
        const ggml_tensor * dst) {
    return ggml_cuda_nvfp4_split_sf(gate) != nullptr && ggml_cuda_nvfp4_split_sf(up) != nullptr && ggml_cuda_nvfp4_split_sf(down) != nullptr &&
        ggml_are_same_shape(gate, up) && down->ne[0] == gate->ne[1] && x->ne[0] == gate->ne[0] && cutlass_src1_ok(x) &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] == down->ne[1] && dst->ne[1] == x->ne[1];
}

void ggml_cuda_cutlass_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_scale, const ggml_tensor * up_scale, const ggml_tensor * down_scale,
        const ggml_tensor * x, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    const int64_t e = gate->ne[0]; // model width
    const int64_t f = gate->ne[1]; // FFN width
    const int64_t n = x->ne[1];

    // gate and up as one batched GEMM over the two weights, in address order (the batch stride of A must be positive)
    const bool gate_first = gate->data < up->data;
    const ggml_tensor * w[2]  = { gate_first ? gate : up, gate_first ? up : gate };
    const ggml_tensor * ws[2] = { gate_first ? gate_scale : up_scale, gate_first ? up_scale : gate_scale };

    // gate/up input quantized once, with the row scale times each weight scale; the batched GEMM reads one copy per batch
    cutlass_b_operand bx(pool, n, e, true);
    cutlass_quantize_src1(x, bx.q.get(), bx.sf.get(), bx.q_size, bx.sf_size, bx.v0(), bx.v1(),
        ws[0] ? (const float *) ws[0]->data : nullptr, ws[1] ? (const float *) ws[1]->data : nullptr, stream);

    // the scales of the three weights in the CUTLASS layout
    const int64_t nsf = f*e/QK_NVFP4_SUB;
    ggml_cuda_pool_alloc<uint8_t> sf_w(pool, 3*nsf);
    {
        ggml_cuda_nvfp4_split_sf_to_cutlass(ggml_cuda_nvfp4_split_sf(w[0]), sf_w.get(),         f, e, stream);
        ggml_cuda_nvfp4_split_sf_to_cutlass(ggml_cuda_nvfp4_split_sf(w[1]), sf_w.get() + nsf,   f, e, stream);
        ggml_cuda_nvfp4_split_sf_to_cutlass(ggml_cuda_nvfp4_split_sf(down), sf_w.get() + 2*nsf, e, f, stream);
    }

    ggml_cuda_pool_alloc<nv_bfloat16> gu(pool, 2*n*f);
    ggml_cuda_cutlass_gemm(CUTLASS_OUT_BF16, w[0]->data, sf_w.get(), bx.q.get(), bx.sf.get(), bx.v0(), gu.get(), f, n, e, stream,
        2, (const char *) w[1]->data - (const char *) w[0]->data, bx.v_size);
    const nv_bfloat16 * g = gu.get() + (gate_first ? 0 : n*f);
    const nv_bfloat16 * u = gu.get() + (gate_first ? n*f : 0);

    // down input: SwiGLU fused into the quantization, the gate/up outputs are read twice and the SwiGLU output is never written
    cutlass_b_operand bh(pool, n, f, false);
    cutlass_quantize<nv_bfloat16, true>(g, u, f, n, f, bh.q.get(), bh.sf.get(), 0, 0, bh.v0(), nullptr,
        down_scale ? (const float *) down_scale->data : nullptr, nullptr, stream);

    ggml_cuda_cutlass_gemm(CUTLASS_OUT_F32, down->data, sf_w.get() + 2*nsf, bh.q.get(), bh.sf.get(), bh.v0(), dst->data, e, n, f, stream);
}

#else

bool ggml_cuda_cutlass_supports_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1, dst);
    return false;
}

void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * scale, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, scale, dst);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
}

bool ggml_cuda_cutlass_supports_ffn(const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, const ggml_tensor * x,
        const ggml_tensor * dst) {
    GGML_UNUSED_VARS(gate, up, down, x, dst);
    return false;
}

void ggml_cuda_cutlass_ffn(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_scale, const ggml_tensor * up_scale, const ggml_tensor * down_scale,
        const ggml_tensor * x, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, gate, up, down, gate_scale, up_scale, down_scale, x, dst);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
}

#endif // GGML_CUDA_CUTLASS
