# CUTLASS NVFP4 prefill in the CUDA backend (prototype)

This prototype runs the NVFP4 matmuls of prompt processing (prefill) through CUTLASS block-scaled GEMMs on Blackwell. It covers the RTX 5090 and RTX PRO Blackwell (`sm_120a`) and the DGX Spark / GB10 (`sm_121a`).

Decode and small batches keep llama.cpp's own kernels. Everything sits behind a build option and a run-time switch, so one binary can A/B the two paths.

- **Status:** prototype, not upstreamed.
- **Base:** upstream master `59b716523`, commit "CUDA: CUTLASS NVFP4 prefill prototype".
- **CUTLASS:** 4.8.1 (SM120 block-scaled tensor-op GEMM, `OpClassBlockScaledTensorOp`).

## Build and run

```sh
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_CUTLASS=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass-v4.8.1
cmake --build build --config Release

GGML_CUDA_CUTLASS=1 ./build/bin/llama-bench -m model-nvfp4.gguf -p 8192 -b 2048 -ub 2048 -n 0   # CUTLASS on
GGML_CUDA_CUTLASS=0 ./build/bin/llama-bench -m model-nvfp4.gguf -p 8192 -b 2048 -ub 2048 -n 0   # master code paths
```

- **Toolchain:** the build needs CUDA 12.9 or newer and the CUDA driver library (`GGML_CUDA_NO_VMM=OFF`). It works with MSVC on Windows and gcc on Linux.
- **With the switch off:** weights keep the normal `block_nvfp4` layout and no CUTLASS code runs.
- **On other GPUs:** the switch is ignored.

## The whole picture

```
 BUILD TIME (cmake -DGGML_CUDA_CUTLASS=ON)
 ┌─────────────────────────────────────────────────────────────────────┐
 │ cutlass/nvfp4-gemm-kernels.cu ──nvcc -fatbin (sm_120a, sm_121a)──►  │
 │ ggml-cutlass-nvfp4.fatbin ──embed.cmake──► byte array in a .c file  │
 │ ──► linked into ggml-cuda (no CUTLASS code in the normal .cu files) │
 └─────────────────────────────────────────────────────────────────────┘

 MODEL LOAD (GGML_CUDA_CUTLASS=1 at run time, Blackwell / GB10 only)
 ┌─────────────────────────────────────────────────────────────────────┐
 │ llama loads weight ──► ggml_backend_cuda_buffer_set_tensor          │
 │        │                                                            │
 │        ▼                                                            │
 │  NVFP4, 2D, op NONE, ne0%64, ne1%128?  (nvfp4_split_candidate)      │
 │        │yes                                   │no                   │
 │        ▼                                      ▼                     │
 │  k_nvfp4_split_pack: store as               normal block_nvfp4      │
 │  [all 4-bit values][all scales]             layout (as master)      │
 │  tensor->extra = &split_tag                                         │
 └─────────────────────────────────────────────────────────────────────┘

 PREFILL GRAPH (ggml_cuda_graph_compute, node by node)
 ┌─────────────────────────────────────────────────────────────────────┐
 │ node i                                                              │
 │   │                                                                 │
 │   ▼                                                                 │
 │ ggml_cuda_try_fuse ──► try_fuse_cutlass_ffn (fusion.cu)             │
 │   pattern: MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU) + MUL_MAT(down)│
 │   all 3 weights split, batch >= 128 (MIN_BATCH)?                    │
 │      │yes                                     │no                   │
 │      ▼                                        ▼                     │
 │  ┌──────── PATH A: fused FFN ────────┐   ggml_cuda_compute_forward  │
 │  │ 1 quantize x -> NVFP4 (once)      │      │                       │
 │  │ 2 re-tile 3 weight scales         │      ▼                       │
 │  │ 3 CUTLASS batched GEMM:           │   MUL_MAT? ──no──► op reads  │
 │  │   gate+up (L=2) -> BF16 scratch   │      │yes          split     │
 │  │ 4 SwiGLU + quantize -> NVFP4      │      ▼             weight?   │
 │  │ 5 CUTLASS GEMM down -> dst (F32)  │   ggml_cuda_mul_mat   │yes   │
 │  │ skips 3 graph nodes               │      │            unpack to  │
 │  └───────────────────────────────────┘      ▼            temp copy  │
 │                                          weight split?              │
 │                                             │yes      │no           │
 │                                             ▼         ▼             │
 │                              supports_mul_mat?    master path       │
 │                           (rows>=2048, batch>=128) (MMQ/MMVQ/cuBLAS)│
 │                              │yes          │no                      │
 │                              ▼             ▼                        │
 │                 ┌─ PATH B: single GEMM ─┐  MMVQ / few-row / MMQ read│
 │                 │ 1 quantize src1       │  the split layout directly│
 │                 │ 2 re-tile scales      │  (decode, small batches)  │
 │                 │ 3 CUTLASS GEMM -> dst │                           │
 │                 └───────────────────────┘                           │
 └─────────────────────────────────────────────────────────────────────┘

 KERNEL LAUNCH (inside PATH A / B)
   first call: cuModuleLoadData(embedded fatbin)
               cuModuleGetFunction("ggml_cutlass_nvfp4_f32" / "_bf16")
   every call: cuLaunchKernel(f, grid, block, smem, ctx.stream(), args)
               on the same stream as ggml, so CUDA graphs capture it too
```

## Files

| File | Role |
|---|---|
| `ggml/CMakeLists.txt` | options `GGML_CUDA_CUTLASS`, `GGML_CUDA_CUTLASS_DIR` |
| `ggml/src/ggml-cuda/CMakeLists.txt` | builds the CUTLASS fatbin and embeds it as a byte array |
| `ggml/src/ggml-cuda/cutlass/nvfp4-gemm-types.cuh` | the GEMM type: 128x128x256 tile, 1x1x1 cluster, ping-pong schedule, epilogue `D = acc * scale[token]` |
| `ggml/src/ggml-cuda/cutlass/nvfp4-gemm-kernels.cu` | the two `extern "C"` kernel entry points (F32 and BF16 output) |
| `ggml/src/ggml-cuda/cutlass/embed.cmake` | fatbin to C array |
| `ggml/src/ggml-cuda/cutlass-nvfp4.cu/.cuh` | module loading, activation quantization, the single-GEMM and fused-FFN paths |
| `ggml/src/ggml-cuda/nvfp4-split.cu/.cuh` | split layout: pack/unpack, set/get, scale re-tiling, temporary unpacked copies |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | split layout in buffer set/get/copy; dispatch in `ggml_cuda_mul_mat`; unpack for other ops |
| `ggml/src/ggml-cuda/fusion.cu` | `ggml_cuda_try_fuse_cutlass_ffn`: the 4-node FFN match |
| `mmq.cu/.cuh`, `mmq-load-tiles.cuh`, `mmq-few.cu`, `mmvq.cu`, `vecdotq.cuh`, `template-instances/mmq-instance-nvfp4-split.cu` | MMQ, few-row MMQ and MMVQ read the split layout in place |
| `tests/test-backend-ops.cpp` | split-layout and CUTLASS cases |

## 1. Build time

- **One separate compilation:** the CUTLASS kernels are compiled by nvcc into one fatbin with `sm_120a` and `sm_121a` code. `embed.cmake` turns it into a C array (`ggml_cuda_cutlass_nvfp4_cubin`) that is linked into `ggml-cuda`.
- **Normal sources untouched:** the regular ggml CUDA sources never include CUTLASS headers. The normal build, its arch list and its compile time don't change.
- **Host-side code:** only `cutlass-nvfp4.cu` includes CUTLASS headers. It uses them to fill the kernel's parameter struct on the host.

## 2. Model load: the split NVFP4 layout

- **Which weights:** with the switch on, every NVFP4 weight that is one contiguous 2D matrix gets the split layout as it is uploaded (`ggml_cuda_nvfp4_split_candidate`). The rows must be a multiple of 128 and the columns a multiple of 64.
- **The layout:** all 4-bit values first, then all block scales:
  - `block_nvfp4` interleaves the values and scales of each 64-value block;
  - the split layout is the same size and close to what CUTLASS reads.
- **The tag:** `tensor->extra` points at a tag, which `ggml_cuda_nvfp4_split_sf()` checks.
- **Transparent to the rest of ggml:** buffer `set_tensor`, `get_tensor`, copies and `memset` convert to and from `block_nvfp4`. The rest of ggml and llama.cpp never sees the split layout.
- **Not split:** MoE expert stacks (3D tensors) and any other tensor keep `block_nvfp4`.

## 3. Dispatch at prefill

For each graph node, `ggml_cuda_try_fuse` first calls `ggml_cuda_try_fuse_cutlass_ffn` (path A). If that does not match, the node runs normally:

- **`MUL_MAT` on a split weight** (`ggml_cuda_mul_mat`):
  - CUTLASS when `ggml_cuda_cutlass_supports_mul_mat` passes (path B);
  - otherwise MMVQ, few-row MMQ or MMQ, which read the split layout in place;
  - otherwise a temporary unpacked `block_nvfp4` copy.
- **Any other op that reads a split weight:** it gets a temporary unpacked copy (`ggml_cuda_compute_forward`).

## 4. Path A: the fused FFN

### What the match requires

| # | Requirement |
|---|---|
| 1 | Nodes `i..i+3` are `MUL_MAT`, `MUL_MAT`, `GLU`, `MUL_MAT`, consecutive in the graph |
| 2 | The GLU is SwiGLU with two separate inputs (not swapped), which are nodes `i` and `i+1` in either order |
| 3 | The down matmul's input is the GLU output |
| 4 | gate and up read the same tensor x (same pointer), and gate, up and GLU have the same shape |
| 5 | Shapes chain: `down->ne[0] == gate->ne[1]`, `x->ne[0] == gate->ne[0]` |
| 6 | All three weights are in the split layout; each per-tensor weight scale, if any, is one F32 value |
| 7 | x is F32 or BF16, 2D, contiguous rows, 16-byte aligned, at least `GGML_CUDA_CUTLASS_MIN_BATCH` (128) tokens |
| 8 | The output is F32 and contiguous |
| 9 | None of the matmuls asks for 8-bit activations (`GGML_PREC_Q8`, or `GGML_CUDA_MMQ_PREC=q8`) |
| 10 | Only the down output is used outside the group (`ggml_can_fuse_subgraph`) |
| 11 | Not disabled by `GGML_CUDA_CUTLASS_FFN=0` |

It does not match:
- a merged `gate_up` weight;
- GeGLU or other GLU types;
- MoE experts (`MUL_MAT_ID`);
- an FFN with a bias or other nodes between the four.

### What runs

`ggml_cuda_cutlass_ffn` queues 7 kernels on ggml's stream. The running example is Qwen3.8-27B: model width e = 5120, FFN width f = 17408, n = 2048 tokens.

```
 HOST SETUP
   order gate/up by address (the batched GEMM needs a positive stride from weight 0 to weight 1)
   pool buffers: quantized x x2 (~11.8 MB), re-tiled scales (~16.7 MB),
                 gate/up result BF16 (~142.6 MB), quantized SwiGLU output (~20 MB)

 K1  quantize x (ours, one CUDA block per token)
       x read ONCE -> NVFP4 values + block scales, written as 2 copies (one per GEMM batch)
       v0[token] = token scale x weight-0 scale,  v1[token] = token scale x weight-1 scale
 K2-K4  re-tile the block scales of gate, up, down into CUTLASS's tile order (ours)
 K5  CUTLASS batched GEMM, L = 2
       batch 0: A = weight 0, B = x copy 0, epilogue x v0  ─┐  BF16 out: gate, up
       batch 1: A = weight 0 + (weight 1 - weight 0) bytes, B = x copy 1, epilogue x v1 ─┘
 K6  SwiGLU + quantize (ours, one CUDA block per token)
       h = silu(gate) * up in registers (never stored), row max -> token scale,
       h as NVFP4 (17.8 MB values + 2.2 MB scales), v[token] = token scale x down weight scale
 K7  CUTLASS GEMM, down: A = down weight, B = h (read via TMA), epilogue x v -> F32, into node i+3's tensor

 the graph loop skips nodes i+1..i+3; gate, up and the GLU output are never produced
```

### Design notes

- **One launch for two weights.** gate and up are one CUTLASS launch with batch count 2: batch 1's weight is found at a fixed byte stride from batch 0. The main gain is that x is quantized once instead of twice. The launch and wave-tail savings are small at prefill sizes.
- **Per-weight scales inside one launch.** Each weight's per-tensor scale is folded into its per-token scale vector (`v0`, `v1`). The epilogue does one FP32 multiply per output, then rounds once.
- **SwiGLU is fused into the quantization, not into the CUTLASS epilogue:**
  - gate[t, j] and up[t, j] are computed by different CTAs (different batches), so no epilogue sees both;
  - NVFP4 needs a token scale from the max over the whole 17408-wide row, which spans many tiles.
  - A row-wise kernel handles both. The full-precision h exists only in registers; only its 4-bit form goes to memory, and the down GEMM reads that like any other NVFP4 input.
- **Same kernel count, less traffic.** The unfused MMQ path also has 7 kernels: quantize x twice, gate, up, GLU, quantize, down. The fused path saves:
  - one read and quantization of x;
  - half of the gate/up write (BF16 instead of F32);
  - the F32 SwiGLU output and its re-read;
  - plus the speed of the CUTLASS GEMMs themselves.

## 5. Path B: one matmul

A `MUL_MAT` on a split weight goes to CUTLASS when all of these hold:
- the weight has at least `GGML_CUDA_CUTLASS_MIN_ROWS` (2048) rows; smaller weights such as attention K/V are faster with MMQ;
- the batch has at least 128 tokens;
- the output is F32 and contiguous;
- the per-tensor scale, if any, is one F32 value;
- the matmul doesn't ask for 8-bit activations.

It then runs three kernels:
1. quantize src1 to NVFP4 with a per-token scale (times the weight scale);
2. re-tile the weight's block scales;
3. one CUTLASS GEMM writing the output directly.

## 6. Kernel launch

- **First call per device:** `cuModuleLoadData` loads the embedded fatbin, and `cuModuleGetFunction` gets `ggml_cutlass_nvfp4_f32` and `ggml_cutlass_nvfp4_bf16`.
- **Every call:**
  - The host fills CUTLASS's `Arguments`, converts them to `Params` (`can_implement` is asserted, and the workspace must be 0).
  - It calls `cuLaunchKernel` on `ctx.stream()`.
- **Ordering:** other ggml kernels and CUDA-graph capture work as usual.
- **Kernels used on this branch:** only the F32-output kernel. The BF16-output kernel serves the scratch of path A and a later BF16-activation branch.

## 7. Precision and accuracy

- **Same precision as master:** both paths use 4-bit activations (W4A4). Master's NVFP4 MMQ quantizes src1 to NVFP4 (`GGML_PREC_Q4`). CUTLASS also quantizes to NVFP4 and refuses matmuls that ask for 8-bit activations, like MMQ.
- **Numeric differences from master** (rounding only):
  - the gate/up results are stored as BF16 inside the fused FFN;
  - CUTLASS's quantizer uses one token scale per row.
- **KLD on the RTX 5090** (wikitext-2, ctx 512, 20 chunks, base = switch-off logits):

| Model | master variants (fusions off / ubatch 256) | CUTLASS on | same top token (on) |
|---|---|---|---|
| Qwen3.8-27B NVIDIA | 0.0382 / 0.0368 | 0.0374 | 90.0% (master variants 90.4-90.5%) |
| Qwen3-32B NVIDIA | 0.1422 / 0.1417 | 0.1332 | 84.9% (84.6-85.1%) |
| Llama-3.1-8B NVIDIA | 0 / 0.0580 | 0.0566 | 88.3% (88.2%) |

  CUTLASS stays inside the spread of master's own harmless variants. 4-bit activations amplify any rounding difference.
- **test-backend-ops on the Spark:** 534/534 NVFP4 cases with the switch on, with every eligible case forced through CUTLASS (`GGML_CUDA_CUTLASS_MIN_BATCH=1 GGML_CUDA_CUTLASS_MIN_ROWS=128`), and with the switch off.

## 8. Measured speed

All runs use one binary with the switch off (master code paths) vs on, alternating rounds, on an otherwise idle GPU.

**RTX 5090, prefill pp512** (on master 2868ee950, 4 rounds of `-r 10`):

| Model | switch off | switch on | gain |
|---|---|---|---|
| Qwen3.8-27B NVIDIA (NVFP4 FFN, FP8 attention/GDN) | 7939 t/s | 9249 t/s | +16.5% |
| Qwen3-32B NVIDIA (all NVFP4) | 8062 t/s | 10429 t/s | +29.4% |
| Llama-3.1-8B NVIDIA (all NVFP4) | 24489 t/s | 34030 t/s | +39.0% |

**DGX Spark, Qwen3.8-27B NVIDIA** (this commit, master 59b716523):

| Test | switch off | switch on | gain |
|---|---|---|---|
| pp512 | 1512 t/s | 1966 t/s | +30.0%* |
| pp8192, ubatch 2048 | 1667 t/s | 1920 t/s | +15.2% |
| pp16384, ubatch 1024 | 1634 t/s | 1907 t/s | +16.7% |
| pp16384, ubatch 2048 | 1595 t/s | 1828 t/s | +14.5% |
| pp16384, ubatch 4096 | 1562 t/s | 1723 t/s | +10.3% |
| pp32768, ubatch 2048 | 1459 t/s | 1651 t/s | +13.2% |
| tg128 | 12.79 t/s | 12.79 t/s | 0.0% |

\* At ubatch 512, master's FFN down projection runs in stream-K mode on GB10 (83% wave efficiency on 48 SMs), which makes the pp512 gain look larger.

**What drives the gain:**
- **Context length doesn't matter:** CUTLASS saves about 80 µs per token at 8k, 16k and 32k. The relative gain shrinks slowly with context only because attention grows.
- **The ubatch does:** 1024 is the fastest setting for both arms.
- **Decode doesn't change:** decode and small batches stay within ±1% (MMVQ and few-row MMQ read the split layout in place).

## 9. Limitations and open items

- **Dense 2D NVFP4 weights only.** MoE expert stacks (`MUL_MAT_ID`) stay on MMQ. Models whose only NVFP4 weights are experts get no gain; a grouped GEMM path would be needed.
- **F32 output only on this branch.** A BF16 output (for BF16 activations) exists on a later branch.
- **Scale re-tiling runs on every call.**
  - Cost: about 20.7 µs per FFN layer on the 5090, about 2.5% of pp512.
  - A persistent copy in CUTLASS's layout would remove it, at +11% of NVFP4 bytes.
- **Scratch from the CUDA pool.** The temporary buffers (~190 MB at a 2048-token ubatch for Qwen3.8) come from the CUDA pool at run time.
  - The graph allocator doesn't plan them.
  - `add_scratch` in `graph_optimize` (#31898) would put them in the compute buffer.
- **Single GPU only.** Views of split weights and non-matmul ops read a temporary unpacked copy.
- **Qwen3-32B tg128 -1.2%** on the 5090 (all projections NVFP4); not investigated.
- **Possible speedups:**
  - PDL for the CUTLASS launches;
  - a tile-config search for the down GEMM;
  - fusing the residual add into the down epilogue.

## Run-time switches

| Variable | Effect |
|---|---|
| `GGML_CUDA_CUTLASS=1` | turn the prototype on: split layout plus paths A and B (Blackwell `sm_120` and GB10 only) |
| `GGML_CUDA_CUTLASS_FFN=0` | turn off path A (the fused FFN) only |
| `GGML_CUDA_CUTLASS_MIN_BATCH=<n>` | minimum batch for CUTLASS, default 128 |
| `GGML_CUDA_CUTLASS_MIN_ROWS=<n>` | minimum weight rows for path B, default 2048 |
| `GGML_CUDA_CUTLASS_SKIP=<text>` | skip path B for weights whose name contains `<text>` |
| `GGML_CUDA_CUTLASS_DEBUG=1` | log every CUTLASS call and every FFN-fusion decision |
