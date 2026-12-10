// Device-only compile (nvcc -cubin -arch=sm_120a), embedded into ggml-cuda and loaded with the driver API.
#include "nvfp4-gemm-types.cuh"

#define GGML_CUTLASS_NVFP4_KERNEL(name, G)                                                                              \
    extern "C" __global__ void __launch_bounds__(G::Kernel::MaxThreadsPerBlock, G::Kernel::MinBlocksPerMultiprocessor) \
    name(CUTLASS_GRID_CONSTANT G::Kernel::Params const params) {                                                       \
        extern __shared__ char smem[];                                                                                  \
        G::Kernel op;                                                                                                   \
        op(params, smem);                                                                                               \
    }

GGML_CUTLASS_NVFP4_KERNEL(ggml_cutlass_nvfp4_f32,  ggml_cutlass_nvfp4::GemmF32)
GGML_CUTLASS_NVFP4_KERNEL(ggml_cutlass_nvfp4_bf16, ggml_cutlass_nvfp4::GemmBF16)
