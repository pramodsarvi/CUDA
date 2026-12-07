# Cheatsheet - cuBLAS / cuBLASLt (verify exact signatures in the cuBLAS docs for your CUDA version)

**Layout**: cuBLAS is column-major. element(i,j) = p[i + j*ld]. ld >= rows (as stored).
**Row-major C=A*B** -> `cublasSgemm(h,N,N, n,m,k, &a, B,ldb=n, A,lda=k, &b, C,ldc=n)` (swap operands, swap m/n).
**GEMM**: C = alpha*op(A)*op(B) + beta*C ; FLOPs = 2MNK ; TFLOP/s = 2MNK / t / 1e12.
**Intensity** square FP32: n/6 FLOP/B. Small/skinny shapes are memory-bound.

| Want | API |
|---|---|
| handle | `cublasCreate/Destroy`, `cublasSetStream` |
| FP32 | `cublasSgemm` |
| mixed types | `cublasGemmEx(..., Atype,lda,Btype,ldb,beta,Ctype,ldc, computeType, CUBLAS_GEMM_DEFAULT)` |
| TF32 | `CUBLAS_COMPUTE_32F_FAST_TF32` |
| FP16/BF16 | `CUDA_R_16F` / `CUDA_R_16BF` + `CUBLAS_COMPUTE_32F` |
| batched, regular | `cublasSgemmStridedBatched` / `cublasGemmStridedBatchedEx` (strides in elements) |
| batched, irregular ptrs | `cublasSgemmBatched` / `cublasGemmBatchedEx` (device ptr arrays) |
| different shapes | grouped batched (new cuBLAS; check docs) |
| fused / FP8 / algos | cuBLASLt |

**cuBLASLt flow**: `cublasLtCreate` -> `MatmulDescCreate(compute, scale)` + `SetAttribute` (TRANSA/B, EPILOGUE, BIAS_POINTER, A/B_SCALE_POINTER) -> `MatrixLayoutCreate(type,rows,cols,ld)` x A,B,C,D -> `MatmulPreferenceCreate` + MAX_WORKSPACE_BYTES -> `MatmulAlgoGetHeuristic` -> `cublasLtMatmul(... &algo, workspace, size, stream)`.
**Epilogues**: DEFAULT, RELU, BIAS, RELU_BIAS, GELU, GELU_BIAS (+AUX variants). Bias length = rows of D.
**Types**: FP16 max 65504 | BF16 8-bit exp, 7 mantissa | TF32 10-bit mantissa | E4M3 max 448 | E5M2 max 57344.
**FP8 (recall; verify)**: Ada/Hopper+, CUDA >= 11.8, "TN" layout, dims %16, FP32 scale pointers, accumulate FP32.
**Workspace**: you allocate once, pass pointer+size; split-K needs it; one per concurrent stream.
**Heuristic**: ranked by prediction; cache per shape; autotune top-N if the last % matters.
**Benchmark**: warm up, events, sync, verify, same precision, report TFLOP/s and % of datasheet peak.
**Pitfalls**: wrong ld, transposed result, FP16 overflow, misalignment, shared handle across threads, no sync before timing.
**Decode GEMM time ~ weight_bytes / memory_bandwidth** (batch small).
