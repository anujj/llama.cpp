# MXFP6 and MXFP8 on CUDA (prototype)

This branch adds native MXFP6 (E2M3) and MXFP8 (E4M3) weights to llama.cpp:
- GGUF types and CPU code;
- a converter for ModelOpt MX checkpoints;
- CUDA kernels for every batch size;
- on RTX Blackwell (sm_120) and DGX Spark (sm_121), prefill through CUTLASS block-scaled GEMMs.

It is a prototype and not upstream.

It was tested with a Qwen4-35B-A3B ModelOpt checkpoint that mixes NVFP4, MXFP6 and MXFP8 layers, on:
- an RTX 5090: Windows, MSVC 2022, CUDA 13.1, Ninja;
- a DGX Spark: Ubuntu 24.04, CUDA 13.1, Ninja.

## Build

CUTLASS is not vendored. Clone the version the kernels were built with:

```sh
git clone -b v4.8.1 --depth 1 https://github.com/NVIDIA/cutlass.git

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DGGML_CUDA_CUTLASS=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass \
      -DCMAKE_CUDA_ARCHITECTURES=120a-real     # RTX 50 / RTX PRO 6000; 121a-real on DGX Spark
cmake --build build
```

- Leave out `-DGGML_CUDA_CUTLASS=ON` to build the native kernels only.
- The CUTLASS kernels are compiled device-only for sm_120a and sm_121a, embedded in the library and launched through the CUDA driver API.
- On DGX Spark use `121a-real`: sm_120a images do not load on GB10.
- If the CUDA toolkit has no `nvml.h` (CUDA 13.1 on DGX Spark), add `-DCMAKE_CUDA_FLAGS=-I/path/to/dir/with/nvml.h`.

## Convert

```sh
python convert_hf_to_gguf.py /path/to/modelopt-mx-checkpoint --outtype auto --outfile model-mx.gguf
```

- MXFP6 and MXFP8 layers are stored as the native `MXFP6_E2M3` and `MXFP8_E4M3` GGUF types, bit-exact with the checkpoint.
- NVFP4 layers stay NVFP4, and unquantized layers stay BF16.

## Run

llama-cli, llama-server, llama-perplexity and llama-bench work as usual. Environment switches:

| Variable | Default | Effect |
|---|---|---|
| `GGML_CUDA_WEIGHT_LAYOUT` | 1 | Repack the MX weights once at load into a split layout (`CUDA0_WL` buffer). `0` keeps the GGUF layout, which also turns CUTLASS off. |
| `GGML_CUDA_CUTLASS` | 1 | CUTLASS GEMMs for prefill on sm_120 / sm_121; they need the repacked layout. `0` turns them off. |
| `GGML_CUDA_CUTLASS_MIN_BATCH` | 128 | Smallest batch for a dense CUTLASS GEMM. |
| `GGML_CUDA_CUTLASS_MOE_MIN_BATCH` | 512 | Smallest batch for a grouped MoE CUTLASS GEMM. |
| `GGML_CUDA_CUTLASS_DEBUG` | 0 | `1` logs every CUTLASS GEMM. It needs `-v`, like the buffer sizes. |

Kernels per step size:

| Tokens per step | MXFP6 | MXFP8 |
|---|---|---|
| 1 | MMVQ: int8 DP4A on the E2M3 values (exact as int8) | matrix-vector kernel: E4M3 to FP32, FP32 dot product |
| 2-24 | MMVQ or few-row MMQ (int8 tensor cores), depending on GPU and batch | matrix-vector up to 8 tokens; few-row W8A16 (FP16 tensor cores) with the repack |
| 25+ | MMQ (int8 tensor cores) | cuBLAS on weights dequantized to BF16 (exact) |
| CUTLASS: dense 128+, MoE 512+ | W6A8: MXFP6 x MXFP8 block-scaled | W8A8: MXFP8 x MXFP8 block-scaled |

Accuracy:
- The native MXFP6 kernels give the same result as a Q8_0 copy of the same weights, since both use q8_1 activations.
- The CUTLASS GEMMs quantize the activations to MXFP8 per 32 values. This adds a small error compared with the native path.

## Benchmark method

The runs behind our numbers:

```sh
# 8K prefill (ubatch 2048) and decode
llama-bench -m model.gguf -fa 1 -p 8192 -ub 2048 -n 128 -r 3
# verify-size steps: a 576-token prompt in ubatches of 3 and 8 tokens
llama-bench -m model.gguf -fa 1 -p 576 -ub 3,8 -n 0 -r 5
```

- The 3- and 8-token rows run the lm_head once per prompt, not once per step.
- Compare models in one session:
  - interleave the runs (A B B A, 2 rounds);
  - do one untimed warm-up run per GGUF;
  - wait for an idle GPU and CPU before each run.
- On DGX Spark (unified memory):
  - evict the GGUF files from the page cache before each run (`posix_fadvise(POSIX_FADV_DONTNEED)`, no root needed);
  - load with `-lm dio`.
  A model left in the page cache slows the runs.
- To compare the two paths, use the same binary with different switches, e.g. `GGML_CUDA_WEIGHT_LAYOUT=0 GGML_CUDA_CUTLASS=0` for the native path.

SPEED-Bench, spec-dec with the model's MTP layer:

```sh
llama-server -m model.gguf --port 9931 -fa on --parallel 1 --jinja --spec-type draft-mtp --spec-draft-n-max 2 \
  --backend-sampling --batch-size 4096 --ubatch-size 512 --ctx-size 32768 -ngl 999 --spec-draft-backend-sampling \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0    # add -lm dio on DGX Spark

pip install -r tools/server/bench/speed-bench/requirements.txt
python tools/server/bench/speed-bench/speed_bench.py --url http://127.0.0.1:9931 --bench qualitative --category coding \
  --osl 1024 --concurrency 1 --output sb.json
```

- `speed_bench.py` sends temperature 0 (greedy). It downloads the dataset, so do not set `HF_HUB_OFFLINE`.
- Report two numbers:
  - the output tok/s per user (`avg_pred_t_s`);
  - the MTP acceptance.
- Time per verify step = sum(predicted_ms) / sum(completion_tokens - draft_n_accepted).
- MTP acceptance depends on the MTP head in the GGUF, not on the weight format. Compare models that have the same head.

Comparison models:
- **NVFP4:** `RadixArk/Qwen4-35B-A3B-NVFP4` (revision 7d83fac3), converted with the same converter (`--outtype auto`). Its non-NVFP4 layers stay BF16.
- **Q4_K_M:** `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_M.
  - To get the same MTP head as the MX checkpoint, use the file from before Unsloth's 2026-12-07 MTP update:
    ```sh
    hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --revision 85a51187d937d87d799be9a10fa30732ee31432c --local-dir <dir>
    ```
  - The current file differs only in the MTP layer (`blk.40`), and its acceptance is higher.

## Known gaps

- The MXFP8 matrix-vector kernel (decode) reaches about 40% of the bandwidth of the int8 kernels.
- MXFP6 is not yet in the fused gate/up/GLU MMQ kernel. Q4_K, Q8_0, NVFP4 and other types already use it.
- Native-path prefill is slower than CUTLASS and has not been analyzed yet. On this path, MXFP6 runs on int8 MMQ and MXFP8 on BF16 cuBLAS.
