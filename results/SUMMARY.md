# Results

## vLLM engine settings

Model `Qwen/Qwen2.5-1.5B-Instruct` on Tesla T4, 15360 MiB, 580.82.07 with vLLM 0.34.0.

| Config | Workload | Concurrency | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | E2E p95 (ms) | Failed | Extra |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | chat | 1 | 60 | 54 | 63 | 16.2 | 2143 | 0 | prefix hit 98% |
| baseline | chat | 8 | 328 | 178 | 231 | 23.2 | 3163 | 0 | prefix hit 98% |
| baseline | chat | 32 | 616 | 414 | 679 | 48.8 | 6872 | 0 | prefix hit 98% |
| baseline | code_edit | 1 | 63 | 98 | 101 | 15.7 | 5396 | 0 | prefix hit 20% |
| baseline | code_edit | 8 | 405 | 172 | 486 | 18.9 | 6811 | 0 | prefix hit 56% |
| no_cuda_graphs | chat | 1 | 28 | 78 | 120 | 34.4 | 5018 | 0 | prefix hit 98% |
| no_cuda_graphs | chat | 8 | 204 | 208 | 215 | 37.9 | 5537 | 0 | prefix hit 98% |
| no_cuda_graphs | chat | 32 | 590 | 385 | 1549 | 50.5 | 7481 | 0 | prefix hit 98% |
| no_prefix_cache | chat | 1 | 52 | 395 | 403 | 16.4 | 2506 | 0 |  |
| no_prefix_cache | chat | 8 | 175 | 1569 | 2569 | 33.6 | 6449 | 0 |  |
| no_prefix_cache | chat | 32 | 235 | 2234 | 9589 | 118.7 | 24532 | 0 |  |
| spec_ngram | code_edit | 1 | 232 | 91 | 96 | 4.1 | 1475 | 0 | spec acceptance 76%, prefix hit 20% |
| spec_ngram | code_edit | 8 | 932 | 157 | 509 | 7.6 | 3066 | 0 | spec acceptance 76%, prefix hit 56% |
| spec_ngram | chat | 1 | 55 | 51 | 57 | 17.7 | 2366 | 0 | spec acceptance 1%, prefix hit 98% |

### What each setting changed (vs baseline)

- Turning CUDA graphs OFF changes decode time per token (TPOT p50) by **+111%** (16.2 -> 34.4).
- Turning prefix caching OFF changes time to first token (TTFT p50) by **+783%** (177.7 -> 1568.5).
- N-gram speculative decoding changes TPOT p50 on code edits by **-74%** (15.7 -> 4.1).
- N-gram speculative decoding changes throughput at concurrency 8 by **+130%** (405.3 -> 932.2).

![chat sweep](chat_sweep.png)

## vLLM vs plain Hugging Face generate()

| Engine | Batch / concurrency | Output tok/s |
|---|---:|---:|
| HF generate | 1 | 30 |
| vLLM | 1 | 60 (**2.0x**) |
| HF generate | 8 | 139 |
| vLLM | 8 | 328 (**2.4x**) |

## Fused softmax kernel (Triton) on Tesla T4

| Shape [B, H, Q, K] | Eager ms (kernels) | torch.compile ms | Triton ms (kernels) | Triton GB/s | Speedup vs eager | Max error |
|---|---:|---:|---:|---:|---:|---:|
| [4, 16, 512, 512] | 2.698 (10) | 0.288 | 0.278 (1) | 242 | 9.72x | 6.1e-05 |
| [4, 16, 1024, 1024] | 9.568 (10) | 3.125 | 1.104 (1) | 243 | 8.67x | 6.1e-05 |
| [2, 16, 2048, 2048] | 19.603 (10) | 4.184 | 2.293 (1) | 234 | 8.55x | 1.5e-05 |
| [1, 16, 4096, 4096] | 37.920 (10) | 6.759 | 4.578 (1) | 235 | 8.28x | 3.1e-05 |
| [32, 16, 16, 2048] | 2.756 (10) | 0.431 | 0.292 (1) | 230 | 9.44x | 4.8e-07 |

![softmax bandwidth](softmax_bandwidth.png)
