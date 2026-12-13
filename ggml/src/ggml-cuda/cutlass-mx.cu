#include "cutlass-mx.cuh"
#include "weight-layout.cuh"

#ifdef GGML_CUDA_CUTLASS

#include <cuda.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "cutlass/mx-gemm-types.cuh"
#include "cutlass/util/packed_stride.hpp"

extern "C" const unsigned char ggml_cuda_cutlass_mx_fatbin[];
extern "C" const size_t        ggml_cuda_cutlass_mx_fatbin_size;

static int ggml_cuda_cutlass_getenv(const char * name, const int def) {
    const char * s = getenv(name);
    return s != nullptr ? atoi(s) : def;
}

// smallest batch (src1 columns) that uses CUTLASS
static int ggml_cuda_cutlass_min_batch() {
    static const int v = ggml_cuda_cutlass_getenv("GGML_CUDA_CUTLASS_MIN_BATCH", 128);
    return v;
}

static bool ggml_cuda_cutlass_debug() {
    static const bool v = ggml_cuda_cutlass_getenv("GGML_CUDA_CUTLASS_DEBUG", 0) != 0;
    return v;
}

namespace {

struct cutlass_mx_module {
    CUmodule   mod          = nullptr;
    CUfunction w6a8_128x128 = nullptr;
    CUfunction w6a8_128x64  = nullptr;
};

} // namespace

bool ggml_cuda_cutlass_available(int device) {
    static const bool enabled = ggml_cuda_cutlass_getenv("GGML_CUDA_CUTLASS", 1) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    return enabled && (cc == GGML_CUDA_CC_BLACKWELL || cc == GGML_CUDA_CC_GB10);
}

static const cutlass_mx_module & ggml_cuda_cutlass_get_module(int device) {
    static std::mutex        mutex;
    static cutlass_mx_module mods[GGML_CUDA_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mutex);
    cutlass_mx_module & m = mods[device];
    if (m.mod == nullptr) {
        ggml_cuda_set_device(device);
        // cuModuleLoadData wants an aligned image
        std::vector<uint64_t> image((ggml_cuda_cutlass_mx_fatbin_size + 7) / 8);
        memcpy(image.data(), ggml_cuda_cutlass_mx_fatbin, ggml_cuda_cutlass_mx_fatbin_size);
        CU_CHECK(cuModuleLoadData(&m.mod, image.data()));
        CU_CHECK(cuModuleGetFunction(&m.w6a8_128x128, m.mod, "ggml_cutlass_w6a8_128x128"));
        CU_CHECK(cuModuleGetFunction(&m.w6a8_128x64,  m.mod, "ggml_cutlass_w6a8_128x64"));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_128x128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_128x128::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_128x64,  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_128x64::Kernel::SharedStorageSize));
    }
    return m;
}

// D (m x n, column-major) = A (m x k) * B (n x k)^T, a_sf and b_sf in the CUTLASS scale layout
template <class G>
static typename G::Kernel::Arguments ggml_cuda_cutlass_gemm_args(const void * a, const void * a_sf, const void * b, const void * b_sf, void * d,
        const int m, const int n, const int k, const int device) {
    using namespace cute;
    using Kern    = typename G::Kernel;
    using StrideA = typename Kern::StrideA;
    using StrideB = typename Kern::StrideB;
    using StrideC = typename Kern::StrideC;
    using StrideD = typename Kern::StrideD;
    using Cfg     = typename Kern::CollectiveMainloop::Sm1xxBlkScaledConfig;

    typename Kern::Arguments args;
    args.mode          = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {m, n, k, 1};
    args.mainloop = {
        (const typename G::ElementA::DataType *) a, cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1}),
        (const typename G::ElementB::DataType *) b, cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1}),
        (const typename G::ElementA::ScaleFactorType *) a_sf, Cfg::tile_atom_to_shape_SFA(make_shape(m, n, k, 1)),
        (const typename G::ElementB::ScaleFactorType *) b_sf, Cfg::tile_atom_to_shape_SFB(make_shape(m, n, k, 1))};
    args.epilogue = {{1.0f, 0.0f}, nullptr, cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1}),
        (typename G::ElementD *) d, cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1})};
    args.hw_info.device_id = device;
    args.hw_info.sm_count  = ggml_cuda_info().devices[device].nsm;
    return args;
}

template <class G>
static bool ggml_cuda_cutlass_gemm_can_implement(const int m, const int n, const int k, const int device) {
    // the pointers only need the alignment of the real ones
    alignas(128) static char dummy[128];
    return G::Kernel::can_implement(ggml_cuda_cutlass_gemm_args<G>(dummy, dummy, dummy, dummy, dummy, m, n, k, device));
}

template <class G>
static void ggml_cuda_cutlass_gemm_launch(CUfunction f, const void * a, const void * a_sf, const void * b, const void * b_sf, void * d,
        const int m, const int n, const int k, const int device, cudaStream_t stream) {
    using Kern = typename G::Kernel;
    const typename Kern::Arguments args = ggml_cuda_cutlass_gemm_args<G>(a, a_sf, b, b_sf, d, m, n, k, device);

    GGML_ASSERT(Kern::can_implement(args));
    GGML_ASSERT(Kern::get_workspace_size(args) == 0);
    typename Kern::Params params = Kern::to_underlying_arguments(args, nullptr);

    const dim3 grid  = Kern::get_grid_shape(params);
    const dim3 block = Kern::get_block_shape();
    void * kargs[] = { &params };
    CU_CHECK(cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, Kern::SharedStorageSize, (CUstream) stream, kargs, nullptr));
}

// The CUTLASS SM1xx scale layout: atoms of 128 rows x 4 scales (512 bytes), the atoms of a row group along K first.
// kblk is the block of 32 values in the row.
static __host__ __device__ __forceinline__ int64_t ggml_cuda_cutlass_sf_index(const int64_t row, const int64_t kblk, const int64_t k) {
    return ((row/128)*(k/128) + kblk/4)*512 + (row % 32)*16 + (row % 128 / 32)*4 + kblk % 4;
}

// 4 values per thread, 8 threads per block of 32 values. The UE8M0 scale is 2^ceil(log2(amax/448)): no E4M3 value is clipped.
template <typename src_t>
static __global__ void k_cutlass_quantize_mxfp8(const src_t * __restrict__ x, const int64_t stride_row, uint8_t * __restrict__ q,
        uint8_t * __restrict__ sf, const int k) {
    const int64_t row   = blockIdx.y;
    const int     i     = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    const bool    valid = i < k;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        const src_t * xr = x + row*stride_row + i;
        if constexpr (std::is_same_v<src_t, float>) {
            const float4 t = *(const float4 *) xr;
            v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w;
        } else {
            const uint2 t = *(const uint2 *) xr;
            const float2 f0 = __bfloat1622float2(*(const nv_bfloat162 *) &t.x);
            const float2 f1 = __bfloat1622float2(*(const nv_bfloat162 *) &t.y);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int offset = 1; offset < 8; offset *= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const uint32_t bits = __float_as_uint(amax / 448.0f);
    const int      e8   = min(int(bits >> 23) + ((bits & 0x7FFFFF) != 0), 254);
    const float    inv  = e8 < 254 ? __uint_as_float(uint32_t(254 - e8) << 23) : __uint_as_float(0x00400000u);

    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0]*inv, v[1]*inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2]*inv, v[3]*inv), __NV_SATFINITE, __NV_E4M3);
    if (valid) {
        *(uint32_t *) (q + row*k + i) = uint32_t(lo) | (uint32_t(hi) << 16);
        if (threadIdx.x % 8 == 0) {
            sf[ggml_cuda_cutlass_sf_index(row, i/32, k)] = (uint8_t) e8;
        }
    }
}

// The row-major scales s of an m x k split weight to the CUTLASS layout, rows past m are zero. One thread per 16 bytes.
static __global__ void k_cutlass_retile_sf(const uint8_t * __restrict__ s, uint8_t * __restrict__ sf, const int64_t m, const int64_t k) {
    const int64_t nkb = k/128;
    const int64_t i   = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (m + 127)/128*nkb*32) {
        return;
    }
    const int64_t r32 = i % 32;
    const int64_t kb  = (i / 32) % nkb;
    const int64_t g   = i / (32*nkb);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t row = g*128 + 32*j + r32;
        w[j] = row < m ? *(const uint32_t *) (s + row*(k/32) + 4*kb) : 0;
    }
    *(uint4 *) (sf + (g*nkb + kb)*512 + r32*16) = make_uint4(w[0], w[1], w[2], w[3]);
}

static void ggml_cuda_cutlass_quantize_src1(const ggml_tensor * src1, uint8_t * q, uint8_t * sf, cudaStream_t stream) {
    const int64_t k  = src1->ne[0];
    const int64_t n  = src1->ne[1];
    const int64_t s1 = src1->nb[1] / ggml_type_size(src1->type);
    const int     block_size = 256;
    const dim3    num_blocks((k/4 + block_size - 1) / block_size, n);
    if (src1->type == GGML_TYPE_F32) {
        k_cutlass_quantize_mxfp8<float><<<num_blocks, block_size, 0, stream>>>((const float *) src1->data, s1, q, sf, k);
    } else {
        k_cutlass_quantize_mxfp8<nv_bfloat16><<<num_blocks, block_size, 0, stream>>>((const nv_bfloat16 *) src1->data, s1, q, sf, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_cutlass_retile_sf(const uint8_t * s, uint8_t * sf, const int64_t m, const int64_t k, cudaStream_t stream) {
    const int64_t nthreads   = (m + 127)/128*(k/128)*32;
    const int     block_size = 256;
    k_cutlass_retile_sf<<<(nthreads + block_size - 1) / block_size, block_size, 0, stream>>>(s, sf, m, k);
    CUDA_CHECK(cudaGetLastError());
}

// fewer than 2 waves of 128x128 tiles: 128x64 tiles
static bool ggml_cuda_cutlass_narrow_tile(const int64_t m, const int64_t n, const int device) {
    return ((m + 127)/128)*((n + 127)/128) < 2*ggml_cuda_info().devices[device].nsm;
}

bool ggml_cuda_cutlass_should_use_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_cutlass_available(device)) {
        return false;
    }
    if (src0->type != GGML_TYPE_MXFP6_E2M3 || !ggml_cuda_wl_is_split(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[0] % 128 != 0) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->nb[0] != ggml_type_size(src1->type) ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[1] % 16 != 0 || !ggml_cuda_is_aligned(src1, 16)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    // requested src1 precisions (e.g. Q8 for 8-bit integer activations) stay with MMQ and cuBLAS
    if (ggml_prec_get_src(dst, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    const int64_t m = src0->ne[1];
    const int64_t n = src1->ne[1];
    const int64_t k = src0->ne[0];
    if (n < ggml_cuda_cutlass_min_batch()) {
        return false;
    }
    return ggml_cuda_cutlass_narrow_tile(m, n, device) ?
        ggml_cuda_cutlass_gemm_can_implement<ggml_cutlass_mx::W6A8_128x64>(m, n, k, device) :
        ggml_cuda_cutlass_gemm_can_implement<ggml_cutlass_mx::W6A8_128x128>(m, n, k, device);
}

void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t m = src0->ne[1];
    const int64_t k = src0->ne[0];
    const int64_t n = src1->ne[1];

    const int device = ctx.device;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<uint8_t> b_q(ctx.pool(), n*k);
    ggml_cuda_pool_alloc<uint8_t> b_sf(ctx.pool(), GGML_PAD(n, 128)*(k/32));
    ggml_cuda_cutlass_quantize_src1(src1, b_q.get(), b_sf.get(), stream);

    ggml_cuda_pool_alloc<uint8_t> a_sf(ctx.pool(), GGML_PAD(m, 128)*(k/32));
    ggml_cuda_cutlass_retile_sf((const uint8_t *) ggml_cuda_wl_scales(src0), a_sf.get(), m, k, stream);

    const cutlass_mx_module & mod = ggml_cuda_cutlass_get_module(device);
    const bool narrow = ggml_cuda_cutlass_narrow_tile(m, n, device);
    if (ggml_cuda_cutlass_debug()) {
        GGML_LOG_INFO("%s: %s [%lld x %lld] x %lld, tile 128x%d\n", __func__, src0->name, (long long) m, (long long) k, (long long) n, narrow ? 64 : 128);
    }
    if (narrow) {
        ggml_cuda_cutlass_gemm_launch<ggml_cutlass_mx::W6A8_128x64>(mod.w6a8_128x64, src0->data, a_sf.get(), b_q.get(), b_sf.get(), dst->data,
            m, n, k, device, stream);
    } else {
        ggml_cuda_cutlass_gemm_launch<ggml_cutlass_mx::W6A8_128x128>(mod.w6a8_128x128, src0->data, a_sf.get(), b_q.get(), b_sf.get(), dst->data,
            m, n, k, device, stream);
    }
}

#else

bool ggml_cuda_cutlass_available(int device) {
    GGML_UNUSED(device);
    return false;
}

bool ggml_cuda_cutlass_should_use_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1, dst);
    return false;
}

void ggml_cuda_cutlass_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
}

#endif // GGML_CUDA_CUTLASS
