// CUTLASS SM120 block-scaled GEMM types for MX weights times MXFP8 activations, shared by the device-only kernels
// (mx-gemm-kernels.cu) and the host code that builds the kernel Params (cutlass-mx.cu). The kernels are launched through the
// driver API: MSVC cannot compile the launch stub of kernels with 128-byte aligned Params (C2719).
//
// A = weights (M x K, row-major = K-major), B = activations (N x K, column-major = K-major), both with UE8M0 scales per
// 32 values in the SM1xx scale layout. D = M x N column-major (the ggml dst layout), D = A*B.
#pragma once

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"

namespace ggml_cutlass_mx {
using namespace cute;

template <class ElementA_, int AlignmentA_, class TileShape_, class Schedule_, class ElementD_>
struct Gemm {
    using ElementA   = ElementA_;
    using LayoutA    = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = AlignmentA_;
    using ElementB   = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using LayoutB    = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 16;
    using ElementD   = ElementD_;
    using ElementC   = void;
    using LayoutD    = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
    using ElementAcc = float;
    using TileShape    = TileShape_;
    using ClusterShape = Shape<_1, _1, _1>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, ElementAcc,
        ElementC, LayoutD, AlignmentD, ElementD, LayoutD, AlignmentD,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
        ElementA, LayoutA, AlignmentA, ElementB, LayoutB, AlignmentB, ElementAcc,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        Schedule_>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, void>;
};

using Coop = cutlass::gemm::KernelTmaWarpSpecializedMxf8f6f4Sm120;
using E2M3 = cutlass::mx_float6_t<cutlass::float_e2m3_t>;

// the kernels in the fatbin, by name: MXFP6 E2M3 weights with 128x128 and 128x64 tiles, F32 output
using W6A8_128x128 = Gemm<E2M3, 128, Shape<_128, _128, _128>, Coop, float>;
using W6A8_128x64  = Gemm<E2M3, 128, Shape<_128, _64,  _128>, Coop, float>;

} // namespace ggml_cutlass_mx
