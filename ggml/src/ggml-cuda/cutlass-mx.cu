#include "cutlass-mx.cuh"
#include "mmid.cuh"
#include "unary.cuh"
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
    CUmodule   mod            = nullptr;
    CUfunction w6a8_128x128   = nullptr;
    CUfunction w6a8_128x64    = nullptr;
    CUfunction w6a8_g_128x64  = nullptr;
    CUfunction w6a8_g_128x32  = nullptr;
    CUfunction w8a8_128x128   = nullptr;
    CUfunction w8a8_128x64    = nullptr;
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
        CU_CHECK(cuModuleGetFunction(&m.w6a8_g_128x64, m.mod, "ggml_cutlass_w6a8_g_128x64"));
        CU_CHECK(cuModuleGetFunction(&m.w6a8_g_128x32, m.mod, "ggml_cutlass_w6a8_g_128x32"));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_128x128,  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_128x128::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_128x64,   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_128x64::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_g_128x64, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_G_128x64::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.w6a8_g_128x32, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W6A8_G_128x32::Kernel::SharedStorageSize));
        CU_CHECK(cuModuleGetFunction(&m.w8a8_128x128, m.mod, "ggml_cutlass_w8a8_128x128"));
        CU_CHECK(cuModuleGetFunction(&m.w8a8_128x64,  m.mod, "ggml_cutlass_w8a8_128x64"));
        CU_CHECK(cuFuncSetAttribute(m.w8a8_128x128,  CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W8A8_128x128::Kernel::SharedStorageSize));
        CU_CHECK(cuFuncSetAttribute(m.w8a8_128x64,   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ggml_cutlass_mx::W8A8_128x64::Kernel::SharedStorageSize));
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

template <typename src_t>
static __device__ __forceinline__ void ggml_cuda_cutlass_load4(const src_t * __restrict__ p, float (&v)[4]) {
    if constexpr (std::is_same_v<src_t, float>) {
        const float4 t = *(const float4 *) p;
        v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w;
    } else {
        const uint2 t = *(const uint2 *) p;
        const float2 f0 = __bfloat1622float2(*(const nv_bfloat162 *) &t.x);
        const float2 f1 = __bfloat1622float2(*(const nv_bfloat162 *) &t.y);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    }
}

// The 4 values of a thread as E4M3 (one byte per value, in order) and the UE8M0 scale e8 of their block of 32 values (8 threads).
// The scale is 2^ceil(log2(amax/448)): no E4M3 value is clipped. All threads of the warp take part.
static __device__ __forceinline__ uint32_t ggml_cuda_cutlass_mxfp8_x4(const float (&v)[4], int & e8) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int offset = 1; offset < 8; offset *= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }
    const uint32_t bits = __float_as_uint(amax / 448.0f);
    e8 = min(int(bits >> 23) + ((bits & 0x7FFFFF) != 0), 254);
    const float inv = e8 < 254 ? __uint_as_float(uint32_t(254 - e8) << 23) : __uint_as_float(0x00400000u);

    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0]*inv, v[1]*inv), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2]*inv, v[3]*inv), __NV_SATFINITE, __NV_E4M3);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// MXFP8 rows of k values: 4 values per thread, row blockIdx.y
template <typename src_t>
static __global__ void k_cutlass_quantize_mxfp8(const src_t * __restrict__ x, const int64_t stride_row, uint8_t * __restrict__ q,
        uint8_t * __restrict__ sf, const int k) {
    const int64_t row   = blockIdx.y;
    const int     i     = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    const bool    valid = i < k;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        ggml_cuda_cutlass_load4(x + row*stride_row + i, v);
    }
    int e8;
    const uint32_t q4 = ggml_cuda_cutlass_mxfp8_x4(v, e8);
    if (valid) {
        *(uint32_t *) (q + row*k + i) = q4;
        if (threadIdx.x % 8 == 0) {
            sf[ggml_cuda_cutlass_sf_index(row, i/32, k)] = (uint8_t) e8;
        }
    }
}

// The row-major scales of m x k split weights to the CUTLASS layout, rows past m are zero. One thread per 16 bytes.
// Matrix blockIdx.y has its scales at s + blockIdx.y*s_stride, they go to sf + blockIdx.y*sf_stride.
static __global__ void k_cutlass_retile_sf(const uint8_t * __restrict__ s, uint8_t * __restrict__ sf, const int64_t m, const int64_t k,
        const int64_t s_stride, const int64_t sf_stride) {
    s  += blockIdx.y*s_stride;
    sf += blockIdx.y*sf_stride;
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

static void ggml_cuda_cutlass_retile_sf(const uint8_t * s, uint8_t * sf, const int64_t m, const int64_t k, cudaStream_t stream,
        const int nmat = 1, const int64_t s_stride = 0, const int64_t sf_stride = 0) {
    const int64_t nthreads   = (m + 127)/128*(k/128)*32;
    const int     block_size = 256;
    const dim3    num_blocks((nthreads + block_size - 1) / block_size, nmat);
    k_cutlass_retile_sf<<<num_blocks, block_size, 0, stream>>>(s, sf, m, k, s_stride, sf_stride);
    CUDA_CHECK(cudaGetLastError());
}


// ---------------------------------------------------------------------------------------------------------------------------
// MUL_MAT_ID: one grouped GEMM over the experts. The (token, slot) entries are sorted by expert (ggml_cuda_launch_mm_ids_helper:
// the skipped slots first, then the experts in ascending order), src1 is gathered and quantized in that order, and the result
// columns are put back into dst.

// the expert of each sorted entry (-1: skipped slot), the sorted entry of each (token, slot) and the first entry of each expert,
// bounds[n_experts] = n_entries
static __global__ void k_cutlass_moe_bounds(const int32_t * __restrict__ ids, const int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_of,
        int32_t * __restrict__ inv, int32_t * __restrict__ bounds, const int n_entries, const int n_expert_used, const int si1, const int n_experts) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n_entries) {
        return;
    }
    inv[ids_dst[j]] = j;
    auto expert = [&](const int jj) {
        const int c = ids_dst[jj];
        return max(ids[(c / n_expert_used)*si1 + c % n_expert_used], -1);
    };
    const int cur  = expert(j);
    const int prev = j > 0 ? expert(j - 1) : -1;
    expert_of[j] = cur;
    for (int e = max(prev + 1, 0); e <= cur; ++e) {
        bounds[e] = j;
    }
    if (j == n_entries - 1) {
        for (int e = max(cur + 1, 0); e <= n_experts; ++e) {
            bounds[e] = n_entries;
        }
    }
}

// the weights that share the sorted src1 (e.g. gate and up): their values, their scales in the CUTLASS layout and their sorted results
struct ggml_cuda_cutlass_moe_weights {
    const char *    a[2];
    const uint8_t * sfa[2];
    float *         d[2];
};

// The group arrays of the grouped GEMM, one CUDA block. Group g is expert g % n_experts of weight g / n_experts (nw weights that
// share src1). pbounds: the first row of each expert in the scales of B, whose experts start at multiples of 128 rows.
template <class G>
static __global__ void k_cutlass_moe_args(
        const int32_t * __restrict__ bounds, int32_t * __restrict__ pbounds, const int n_experts, const int nw, const int m, const int k,
        typename G::ProblemShape::UnderlyingProblemShape * problem,
        const typename G::ElementA::DataType ** ptr_a, typename G::Kernel::InternalStrideA * stride_a,
        const typename G::ElementB::DataType ** ptr_b, typename G::Kernel::InternalStrideB * stride_b,
        const typename G::ElementA::ScaleFactorType ** ptr_sfa, typename G::Kernel::CollectiveMainloop::InternalLayoutSFA * layout_sfa,
        const typename G::ElementB::ScaleFactorType ** ptr_sfb, typename G::Kernel::CollectiveMainloop::InternalLayoutSFB * layout_sfb,
        typename G::ElementD ** ptr_d, typename G::Kernel::InternalStrideD * stride_d,
        const ggml_cuda_cutlass_moe_weights wts, const int64_t a_stride, const int64_t sfa_stride, const uint8_t * b, const uint8_t * sfb) {
    using namespace cute;
    using Cfg = typename G::Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    if (threadIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < n_experts; ++e) {
            pbounds[e] = sum;
            sum += GGML_PAD(bounds[e + 1] - bounds[e], 128);
        }
        pbounds[n_experts] = sum;
    }
    __syncthreads();

    for (int g = threadIdx.x; g < nw*n_experts; g += blockDim.x) {
        const int w = g / n_experts;
        const int e = g % n_experts;
        const int n = bounds[e + 1] - bounds[e];
        problem[g]    = make_shape(m, n, k);
        ptr_a[g]      = (const typename G::ElementA::DataType *) (wts.a[w] + e*a_stride);
        stride_a[g]   = cutlass::make_cute_packed_stride(typename G::Kernel::InternalStrideA{}, {m, k, 1});
        ptr_b[g]      = (const typename G::ElementB::DataType *) (b + (int64_t) bounds[e]*k);
        stride_b[g]   = cutlass::make_cute_packed_stride(typename G::Kernel::InternalStrideB{}, {n, k, 1});
        ptr_sfa[g]    = (const typename G::ElementA::ScaleFactorType *) (wts.sfa[w] + e*sfa_stride);
        layout_sfa[g] = Cfg::tile_atom_to_shape_SFA(make_shape(m, n, k, 1));
        ptr_sfb[g]    = (const typename G::ElementB::ScaleFactorType *) (sfb + (int64_t) pbounds[e]*(k/32));
        layout_sfb[g] = Cfg::tile_atom_to_shape_SFB(make_shape(m, n, k, 1));
        ptr_d[g]      = (typename G::ElementD *) (wts.d[w] + (int64_t) bounds[e]*m);
        stride_d[g]   = cutlass::make_cute_packed_stride(typename G::Kernel::InternalStrideD{}, {m, n, 1});
    }
}

// src1 rows of the sorted entries to MXFP8: 4 values per thread, entry blockIdx.y.
// up != nullptr: src1 is the gate of a SwiGLU, the rows are silu(src1) * up (up has the layout of src1).
template <typename src_t>
static __global__ void k_cutlass_moe_quantize(const char * __restrict__ src1, const char * __restrict__ up, const int64_t nb11,
        const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ expert_of, const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ pbounds, uint8_t * __restrict__ q, uint8_t * __restrict__ sf, const int k) {
    const int64_t j = blockIdx.y;
    const int     e = expert_of[j];
    if (e < 0) {
        return;
    }
    const int  i     = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    const bool valid = i < k;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        ggml_cuda_cutlass_load4((const src_t *) (src1 + ids_src1[j]*nb11) + i, v);
        if (up) {
            float u[4];
            ggml_cuda_cutlass_load4((const src_t *) (up + ids_src1[j]*nb11) + i, u);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                v[l] = ggml_cuda_op_silu_single(v[l]) * u[l];
            }
        }
    }
    int e8;
    const uint32_t q4 = ggml_cuda_cutlass_mxfp8_x4(v, e8);
    if (valid) {
        *(uint32_t *) (q + j*k + i) = q4;
        if (threadIdx.x % 8 == 0) {
            sf[(int64_t) pbounds[e]*(k/32) + ggml_cuda_cutlass_sf_index(j - bounds[e], i/32, k)] = (uint8_t) e8;
        }
    }
}

// the result columns of the sorted entries to dst: 4 values per thread, entry blockIdx.y
static __global__ void k_cutlass_moe_scatter(const float * __restrict__ d, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ expert_of,
        float * __restrict__ dst, const int m, const int n_expert_used, const int64_t s1, const int64_t s2) {
    const int64_t j = blockIdx.y;
    const int     i = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (expert_of[j] < 0 || i >= m) {
        return;
    }
    const int c = ids_dst[j];
    *(float4 *) (dst + (c / n_expert_used)*s2 + (c % n_expert_used)*s1 + i) = *(const float4 *) (d + j*m + i);
}

// dst = sum over the slots of (result * expert_scale) * weights, from the sorted results: 4 values per thread, token blockIdx.y
static __global__ void k_cutlass_moe_weighted_sum(const float * __restrict__ d, const int32_t * __restrict__ inv, const int32_t * __restrict__ expert_of,
        const float * __restrict__ expert_scale, const float * __restrict__ weights, float * __restrict__ dst, const int m, const int n_expert_used) {
    const int64_t token = blockIdx.y;
    const int     i     = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i >= m) {
        return;
    }
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int slot = 0; slot < n_expert_used; ++slot) {
        const int64_t row = token*n_expert_used + slot;
        const int     j   = inv[row];
        if (expert_of[j] < 0) {
            continue; // a skipped slot adds zero
        }
        const float  scale = expert_scale ? expert_scale[row] : 1.0f;
        const float  w     = weights[row];
        const float4 v     = *(const float4 *) (d + (int64_t) j*m + i);
        sum.x += (v.x*scale)*w;
        sum.y += (v.y*scale)*w;
        sum.z += (v.z*scale)*w;
        sum.w += (v.w*scale)*w;
    }
    *(float4 *) (dst + token*m + i) = sum;
}

// The device memory of the group arrays of a grouped GEMM with ngroups groups, in one pool buffer.
template <class G>
struct ggml_cuda_cutlass_groups {
    using Kern = typename G::Kernel;
    ggml_cuda_pool_alloc<char> buf;
    typename G::ProblemShape::UnderlyingProblemShape * problem;
    const typename G::ElementA::DataType ** ptr_a;
    typename Kern::InternalStrideA * stride_a;
    const typename G::ElementB::DataType ** ptr_b;
    typename Kern::InternalStrideB * stride_b;
    const typename G::ElementA::ScaleFactorType ** ptr_sfa;
    typename Kern::CollectiveMainloop::InternalLayoutSFA * layout_sfa;
    const typename G::ElementB::ScaleFactorType ** ptr_sfb;
    typename Kern::CollectiveMainloop::InternalLayoutSFB * layout_sfb;
    typename G::ElementD ** ptr_d;
    typename Kern::InternalStrideD * stride_d;

    ggml_cuda_cutlass_groups(ggml_cuda_pool & pool, const int ngroups) : buf(pool) {
        size_t off = 0;
        auto carve = [&](auto *& p) {
            off = GGML_PAD(off, 128);
            const size_t o = off;
            off += ngroups*sizeof(*p);
            return o;
        };
        const size_t o_problem = carve(problem);
        const size_t o_ptr_a = carve(ptr_a), o_stride_a = carve(stride_a);
        const size_t o_ptr_b = carve(ptr_b), o_stride_b = carve(stride_b);
        const size_t o_ptr_sfa = carve(ptr_sfa), o_layout_sfa = carve(layout_sfa);
        const size_t o_ptr_sfb = carve(ptr_sfb), o_layout_sfb = carve(layout_sfb);
        const size_t o_ptr_d = carve(ptr_d), o_stride_d = carve(stride_d);
        char * base = buf.alloc(off);
        problem    = (decltype(problem))    (base + o_problem);
        ptr_a      = (decltype(ptr_a))      (base + o_ptr_a);
        stride_a   = (decltype(stride_a))   (base + o_stride_a);
        ptr_b      = (decltype(ptr_b))      (base + o_ptr_b);
        stride_b   = (decltype(stride_b))   (base + o_stride_b);
        ptr_sfa    = (decltype(ptr_sfa))    (base + o_ptr_sfa);
        layout_sfa = (decltype(layout_sfa)) (base + o_layout_sfa);
        ptr_sfb    = (decltype(ptr_sfb))    (base + o_ptr_sfb);
        layout_sfb = (decltype(layout_sfb)) (base + o_layout_sfb);
        ptr_d      = (decltype(ptr_d))      (base + o_ptr_d);
        stride_d   = (decltype(stride_d))   (base + o_stride_d);
    }
};

template <class G>
static void ggml_cuda_cutlass_grouped_launch(CUfunction f, const ggml_cuda_cutlass_groups<G> & gr, const int ngroups,
        ggml_cuda_pool & pool, const int device, cudaStream_t stream) {
    using Kern = typename G::Kernel;

    typename Kern::Arguments args;
    args.mode          = cutlass::gemm::GemmUniversalMode::kGrouped;
    args.problem_shape = {ngroups, gr.problem, nullptr};
    args.mainloop      = {gr.ptr_a, gr.stride_a, gr.ptr_b, gr.stride_b, gr.ptr_sfa, gr.layout_sfa, gr.ptr_sfb, gr.layout_sfb};
    decltype(args.epilogue.thread) fusion_args{};
    fusion_args.alpha = 1.0f;
    fusion_args.beta  = 0.0f;
    args.epilogue = {fusion_args, nullptr, gr.stride_d, gr.ptr_d, gr.stride_d};
    args.hw_info.device_id = device;
    args.hw_info.sm_count  = ggml_cuda_info().devices[device].nsm;

    GGML_ASSERT(Kern::can_implement(args));
    ggml_cuda_pool_alloc<char> workspace(pool, std::max<size_t>(Kern::get_workspace_size(args), 1));
    GGML_ASSERT(Kern::initialize_workspace(args, workspace.get(), stream) == cutlass::Status::kSuccess);
    typename Kern::Params params = Kern::to_underlying_arguments(args, workspace.get());

    const dim3 grid  = Kern::get_grid_shape(params);
    const dim3 block = Kern::get_block_shape();
    void * kargs[] = { &params };
    CU_CHECK(cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, Kern::SharedStorageSize, (CUstream) stream, kargs, nullptr));
}

static int ggml_cuda_cutlass_moe_min_batch() {
    static const int v = ggml_cuda_cutlass_getenv("GGML_CUDA_CUTLASS_MOE_MIN_BATCH", 512);
    return v;
}

bool ggml_cuda_cutlass_should_use_mul_mat_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_cutlass_available(device)) {
        return false;
    }
    if (src0->type != GGML_TYPE_MXFP6_E2M3 || !ggml_cuda_wl_is_split(src0) || src0->ne[3] != 1 || src0->ne[0] % 128 != 0 || src0->ne[1] % 128 != 0) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || src1->nb[0] != ggml_type_size(src1->type) ||
            src1->ne[3] != 1 || src1->nb[1] % 16 != 0 || !ggml_cuda_is_aligned(src1, 16)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != ggml_type_size(ids->type)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ggml_prec_get_src(dst, 1) != GGML_PREC_UNDEFINED) {
        return false;
    }
    return ids->ne[1] >= ggml_cuda_cutlass_moe_min_batch();
}

// the result columns of a MUL_MAT_ID through the grouped GEMM, in the order of the sorted entries
struct ggml_cuda_cutlass_moe_result {
    ggml_cuda_pool_alloc<int32_t> ids_dst;
    ggml_cuda_pool_alloc<int32_t> expert_of;
    ggml_cuda_pool_alloc<int32_t> inv;
    ggml_cuda_pool_alloc<float>   d;

    explicit ggml_cuda_cutlass_moe_result(ggml_cuda_pool & pool) : ids_dst(pool), expert_of(pool), inv(pool), d(pool) {}
};

// dst: the MUL_MAT_ID result, only the rows of skipped slots are written (zeros).
// up != nullptr: src1 is the gate of a SwiGLU whose result is the input of the MUL_MAT_ID, up its other input.
static void ggml_cuda_cutlass_moe_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst, ggml_cuda_cutlass_moe_result & res, const ggml_tensor * up = nullptr) {
    const int64_t m          = src0->ne[1];
    const int64_t k          = src0->ne[0];
    const int64_t n_experts  = src0->ne[2];
    const int64_t n_used     = ids->ne[0];
    const int64_t n_tokens   = ids->ne[1];
    const int64_t n_entries  = n_used*n_tokens;

    const int device = ctx.device;
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // the pool frees in reverse order of allocation: the result first, it outlives the temporary buffers
    res.ids_dst.alloc(n_entries);
    res.expert_of.alloc(n_entries);
    res.inv.alloc(n_entries);
    res.d.alloc(n_entries*m);

    // sort the entries by expert, zero the dst rows of skipped slots
    const int tile_width = 128;
    ggml_cuda_pool_alloc<int32_t> ids_src1(pool, n_entries);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(pool, (n_entries + tile_width - 1)/tile_width + n_experts);
    const int si1  = ids->nb[1] / ggml_type_size(ids->type);
    const int sis1 = src1->nb[2] / src1->nb[1];
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), res.ids_dst.get(), tile_spec.get(),
        n_experts, n_tokens, n_used, src1->ne[1], tile_width, si1, sis1, /*write_inverse =*/ false,
        (float *) dst->data, m, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float), stream);

    ggml_cuda_pool_alloc<int32_t> bounds(pool, n_experts + 1);
    ggml_cuda_pool_alloc<int32_t> pbounds(pool, n_experts + 1);
    k_cutlass_moe_bounds<<<(n_entries + 255)/256, 256, 0, stream>>>((const int32_t *) ids->data, res.ids_dst.get(), res.expert_of.get(), res.inv.get(),
        bounds.get(), n_entries, n_used, si1, n_experts);
    CUDA_CHECK(cudaGetLastError());

    // few tokens per expert on average: narrower tiles
    const bool narrow = n_entries < 48*n_experts;
    using G64 = ggml_cutlass_mx::W6A8_G_128x64;
    using G32 = ggml_cutlass_mx::W6A8_G_128x32;

    // B: the sorted src1 rows (with room for the skipped ones), its scales with every expert padded to 128 rows
    ggml_cuda_pool_alloc<uint8_t> b_q(pool, n_entries*k);
    ggml_cuda_pool_alloc<uint8_t> b_sf(pool, (n_entries + 128*n_experts)*(k/32));

    // A: the scales of all experts in the CUTLASS layout
    const int64_t sfa_stride = m*(k/32);
    ggml_cuda_pool_alloc<uint8_t> a_sf(pool, n_experts*sfa_stride);
    ggml_cuda_cutlass_retile_sf((const uint8_t *) ggml_cuda_wl_scales(src0), a_sf.get(), m, k, stream, n_experts, src0->nb[2], sfa_stride);

    ggml_cuda_cutlass_moe_weights wts = {};
    wts.a[0]   = (const char *) src0->data;
    wts.sfa[0] = a_sf.get();
    wts.d[0]   = res.d.get();

    auto run = [&](auto gemm_tag, CUfunction f) {
        using G = decltype(gemm_tag);
        ggml_cuda_cutlass_groups<G> gr(pool, n_experts);
        k_cutlass_moe_args<G><<<1, 256, 0, stream>>>(bounds.get(), pbounds.get(), n_experts, 1, m, k,
            gr.problem, gr.ptr_a, gr.stride_a, gr.ptr_b, gr.stride_b, gr.ptr_sfa, gr.layout_sfa, gr.ptr_sfb, gr.layout_sfb, gr.ptr_d, gr.stride_d,
            wts, src0->nb[2], sfa_stride, b_q.get(), b_sf.get());
        CUDA_CHECK(cudaGetLastError());

        const int block_size = 256;
        const dim3 num_blocks((k/4 + block_size - 1) / block_size, n_entries);
        const char * up_data = up ? (const char *) up->data : nullptr;
        if (src1->type == GGML_TYPE_F32) {
            k_cutlass_moe_quantize<float><<<num_blocks, block_size, 0, stream>>>((const char *) src1->data, up_data, src1->nb[1], ids_src1.get(),
                res.expert_of.get(), bounds.get(), pbounds.get(), b_q.get(), b_sf.get(), k);
        } else {
            k_cutlass_moe_quantize<nv_bfloat16><<<num_blocks, block_size, 0, stream>>>((const char *) src1->data, up_data, src1->nb[1], ids_src1.get(),
                res.expert_of.get(), bounds.get(), pbounds.get(), b_q.get(), b_sf.get(), k);
        }
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_cutlass_grouped_launch<G>(f, gr, n_experts, pool, device, stream);
    };
    const cutlass_mx_module & mod = ggml_cuda_cutlass_get_module(device);
    if (ggml_cuda_cutlass_debug()) {
        GGML_LOG_INFO("%s: %s [%lld x %lld] x %lld experts, %lld entries, tile 128x%d\n", __func__, src0->name, (long long) m, (long long) k,
            (long long) n_experts, (long long) n_entries, narrow ? 32 : 64);
    }
    if (narrow) {
        run(G32{}, mod.w6a8_g_128x32);
    } else {
        run(G64{}, mod.w6a8_g_128x64);
    }
}

void ggml_cuda_cutlass_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    ggml_cuda_cutlass_moe_result res(ctx.pool());
    ggml_cuda_cutlass_moe_gemm(ctx, src0, src1, ids, dst, res);

    const int64_t m         = src0->ne[1];
    const int64_t n_used    = ids->ne[0];
    const int64_t n_entries = n_used*ids->ne[1];
    const int block_size = 256;
    const dim3 num_blocks((m/4 + block_size - 1) / block_size, n_entries);
    k_cutlass_moe_scatter<<<num_blocks, block_size, 0, ctx.stream()>>>(res.d.get(), res.ids_dst.get(), res.expert_of.get(), (float *) dst->data, m, n_used,
        dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_cutlass_mul_mat_id_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mmid,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst) {
    const ggml_tensor * src0 = mmid->src[0];
    const ggml_tensor * ids  = mmid->src[2];
    if (ggml_cuda_cutlass_debug()) {
        GGML_LOG_INFO("%s: %s%s with the weighted sum into %s\n", __func__, glu ? "SwiGLU + " : "", mmid->name, dst->name);
    }
    ggml_cuda_cutlass_moe_result res(ctx.pool());
    if (glu) {
        GGML_ASSERT(mmid->src[1] == glu);
        ggml_cuda_cutlass_moe_gemm(ctx, src0, glu->src[0], ids, mmid, res, glu->src[1]);
    } else {
        ggml_cuda_cutlass_moe_gemm(ctx, src0, mmid->src[1], ids, mmid, res);
    }

    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || (expert_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(expert_scale)));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));

    const int64_t m        = src0->ne[1];
    const int64_t n_tokens = ids->ne[1];
    const int block_size = 256;
    const dim3 num_blocks((m/4 + block_size - 1) / block_size, n_tokens);
    k_cutlass_moe_weighted_sum<<<num_blocks, block_size, 0, ctx.stream()>>>(res.d.get(), res.inv.get(), res.expert_of.get(),
        expert_scale ? (const float *) expert_scale->data : nullptr, (const float *) weights->data, (float *) dst->data, m, ids->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

// fewer than 2 waves of 128x128 tiles: 128x64 tiles
static bool ggml_cuda_cutlass_narrow_tile(const int64_t m, const int64_t n, const int device) {
    return ((m + 127)/128)*((n + 127)/128) < 2*ggml_cuda_info().devices[device].nsm;
}

// the dense GEMMs of a weight type: 128x128 and 128x64 tiles
template <class G128, class G64>
struct ggml_cuda_cutlass_dense {
    static bool can_implement(const int m, const int n, const int k, const int device) {
        return ggml_cuda_cutlass_narrow_tile(m, n, device) ?
            ggml_cuda_cutlass_gemm_can_implement<G64>(m, n, k, device) : ggml_cuda_cutlass_gemm_can_implement<G128>(m, n, k, device);
    }
    static void launch(CUfunction f128, CUfunction f64, const void * a, const void * a_sf, const void * b, const void * b_sf, void * d,
            const int m, const int n, const int k, const int device, cudaStream_t stream) {
        if (ggml_cuda_cutlass_narrow_tile(m, n, device)) {
            ggml_cuda_cutlass_gemm_launch<G64>(f64, a, a_sf, b, b_sf, d, m, n, k, device, stream);
        } else {
            ggml_cuda_cutlass_gemm_launch<G128>(f128, a, a_sf, b, b_sf, d, m, n, k, device, stream);
        }
    }
};

using ggml_cuda_cutlass_dense_mxfp6 = ggml_cuda_cutlass_dense<ggml_cutlass_mx::W6A8_128x128, ggml_cutlass_mx::W6A8_128x64>;
using ggml_cuda_cutlass_dense_mxfp8 = ggml_cuda_cutlass_dense<ggml_cutlass_mx::W8A8_128x128, ggml_cutlass_mx::W8A8_128x64>;

static bool ggml_cuda_cutlass_dense_supported(const ggml_type type) {
    return type == GGML_TYPE_MXFP6_E2M3 || type == GGML_TYPE_MXFP8_E4M3;
}

bool ggml_cuda_cutlass_should_use_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_cutlass_available(device)) {
        return false;
    }
    if (!ggml_cuda_cutlass_dense_supported(src0->type) || !ggml_cuda_wl_is_split(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->ne[0] % 128 != 0) {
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
    switch (src0->type) {
        case GGML_TYPE_MXFP6_E2M3: return ggml_cuda_cutlass_dense_mxfp6::can_implement(m, n, k, device);
        // weights with fewer rows than one tile (e.g. linear attention alpha/beta) stay with cuBLAS, and so do GEMMs with few
        // 128x64 tiles (e.g. 256 x 8192 at 512 tokens), for which the BF16 GEMM of cuBLAS splits K and is faster
        case GGML_TYPE_MXFP8_E4M3:
            return m >= 128 && ((m + 127)/128)*((n + 63)/64) >= ggml_cuda_info().devices[device].nsm/8 &&
                ggml_cuda_cutlass_dense_mxfp8::can_implement(m, n, k, device);
        default:                   return false;
    }
}

void ggml_cuda_cutlass_retile_weight_scales(const ggml_tensor * w, void * sf, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_wl_is_split(w) && w->ne[2] == 1 && w->ne[3] == 1);
    ggml_cuda_cutlass_retile_sf((const uint8_t *) ggml_cuda_wl_scales(w), (uint8_t *) sf, w->ne[1], w->ne[0], stream);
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

    // the weight scales in the CUTLASS layout: kept with MXFP8 weights (ggml_cuda_wl_tiled_scales), else re-tiled here
    const void * a_sf_kept = ggml_cuda_wl_tiled_scales(src0);
    ggml_cuda_pool_alloc<uint8_t> a_sf(ctx.pool());
    if (a_sf_kept == nullptr) {
        a_sf.alloc(GGML_PAD(m, 128)*(k/32));
        ggml_cuda_cutlass_retile_sf((const uint8_t *) ggml_cuda_wl_scales(src0), a_sf.get(), m, k, stream);
    }
    const void * a_sf_ptr = a_sf_kept ? a_sf_kept : a_sf.get();

    const cutlass_mx_module & mod = ggml_cuda_cutlass_get_module(device);
    const bool narrow = ggml_cuda_cutlass_narrow_tile(m, n, device);
    if (ggml_cuda_cutlass_debug()) {
        GGML_LOG_INFO("%s: %s [%lld x %lld] x %lld, tile 128x%d\n", __func__, src0->name, (long long) m, (long long) k, (long long) n, narrow ? 64 : 128);
    }
    switch (src0->type) {
        case GGML_TYPE_MXFP6_E2M3:
            ggml_cuda_cutlass_dense_mxfp6::launch(mod.w6a8_128x128, mod.w6a8_128x64, src0->data, a_sf_ptr, b_q.get(), b_sf.get(), dst->data,
                m, n, k, device, stream);
            break;
        case GGML_TYPE_MXFP8_E4M3:
            ggml_cuda_cutlass_dense_mxfp8::launch(mod.w8a8_128x128, mod.w8a8_128x64, src0->data, a_sf_ptr, b_q.get(), b_sf.get(), dst->data,
                m, n, k, device, stream);
            break;
        default:
            GGML_ABORT("%s: no CUTLASS GEMM for %s", __func__, ggml_type_name(src0->type));
    }
}

#else

bool ggml_cuda_cutlass_available(int device) {
    GGML_UNUSED(device);
    return false;
}

bool ggml_cuda_cutlass_should_use_mul_mat_id(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1, ids, dst);
    return false;
}

void ggml_cuda_cutlass_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
}

void ggml_cuda_cutlass_retile_weight_scales(const ggml_tensor * w, void * sf, cudaStream_t stream) {
    GGML_UNUSED_VARS(w, sf, stream);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
}

void ggml_cuda_cutlass_mul_mat_id_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * mmid,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, glu, mmid, expert_scale, weights, dst);
    GGML_ABORT("built without GGML_CUDA_CUTLASS");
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
