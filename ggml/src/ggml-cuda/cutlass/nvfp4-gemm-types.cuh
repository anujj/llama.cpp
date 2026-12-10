// CUTLASS SM120 NVFP4 x NVFP4 GEMM types, shared by the device-only cubin (nvfp4-gemm-kernels.cu) and the host code that builds
// the kernel Params (cutlass-nvfp4.cu). The kernels are launched through the driver API: MSVC cannot compile the launch stub of
// kernels with 128-byte aligned Params (C2719), so no cutlass::device_kernel is instantiated on the host.
//
// A = weights (M x K, row-major = K-major), B = activations (N x K, column-major = K-major), both nv_float4_t<e2m1> with UE4M3
// scales per 16 values in the SM1xx scale layout. D = M x N column-major (the ggml dst layout), D = acc * scale[n].
#pragma once

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"

namespace ggml_cutlass_nvfp4 {
using namespace cute;

template <class TileShape_, class Schedule_, class ElementD_>
struct Gemm {
    using ElementA   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutA    = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = 32;
    using ElementB   = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutB    = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 32;
    using ElementD   = ElementD_;
    using ElementC   = void;
    using LayoutD    = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
    using ElementAcc = float;
    using TileShape    = TileShape_;
    using ClusterShape = Shape<_1, _1, _1>;

    using RowScale = cutlass::epilogue::fusion::Sm90RowBroadcast<0, TileShape, float, float, Stride<_0, _1, int64_t>>;
    using FusionOp = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>,
        cutlass::epilogue::fusion::Sm90AccFetch, RowScale>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementAcc,
        ElementC, LayoutD, AlignmentD, ElementD, LayoutD, AlignmentD,
        cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOp>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
        ElementA, LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB, ElementAcc,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        Schedule_>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
};

using Ping = cutlass::gemm::KernelTmaWarpSpecializedPingpongNvf4Sm120;

// the kernels in the cubin, by name
using GemmF32  = Gemm<Shape<_128, _128, _256>, Ping, float>;
using GemmBF16 = Gemm<Shape<_128, _128, _256>, Ping, cutlass::bfloat16_t>;

} // namespace ggml_cutlass_nvfp4
