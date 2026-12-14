// Device-only compile (nvcc -fatbin, sm_120a and sm_121a), embedded into ggml-cuda and loaded with the driver API.
#include "mx-gemm-types.cuh"

#define GGML_CUTLASS_MX_KERNEL(name, G)                                                                                 \
    extern "C" __global__ void __launch_bounds__(G::Kernel::MaxThreadsPerBlock, G::Kernel::MinBlocksPerMultiprocessor) \
    name(CUTLASS_GRID_CONSTANT G::Kernel::Params const params) {                                                       \
        extern __shared__ char smem[];                                                                                  \
        G::Kernel op;                                                                                                   \
        op(params, smem);                                                                                               \
    }

GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w6a8_128x128, ggml_cutlass_mx::W6A8_128x128)
GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w6a8_128x64,  ggml_cutlass_mx::W6A8_128x64)
GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w6a8_g_128x64, ggml_cutlass_mx::W6A8_G_128x64)
GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w6a8_g_128x32, ggml_cutlass_mx::W6A8_G_128x32)
GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w8a8_128x128, ggml_cutlass_mx::W8A8_128x128)
GGML_CUTLASS_MX_KERNEL(ggml_cutlass_w8a8_128x64,  ggml_cutlass_mx::W8A8_128x64)
