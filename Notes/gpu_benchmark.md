# NeuroSonic CUDA Benchmark

## Environment

- Platform: UofT CS Teaching Labs — Coral Cluster
- GPU: NVIDIA RTX A4000, 16 GB
- PyTorch: 2.13.0+cu132
- CUDA: 13.2
- Precision: BF16 automatic mixed precision
- Model parameters: 374,661,760
- Transformer blocks: 16
- Hidden dimension: 1024
- Attention heads: 16
- Attention implementation: PyTorch SDPA

## Benchmark Results

| Batch size | Step time (s) | Samples/s | Allocated VRAM (GiB) | Reserved VRAM (GiB) |
|---|---:|---:|---:|---:|
| 1 | 0.162 | 6.178 | 5.652 | 6.180 |
| 2 | 0.161 | 12.446 | 5.662 | 6.180 |
| 4 | 0.166 | 24.071 | 5.972 | 6.354 |

## Findings

- All three benchmark configurations completed successfully.
- Increasing batch size from 1 to 4 improved throughput by approximately 3.90 times.
- Peak allocated VRAM increased by only 0.320 GiB.
- AdamW accounted for approximately half of the measured optimization step time.
- No CUDA out-of-memory errors or non-finite loss or gradient errors were observed.

## Limitations

- Synthetic EEG–audio pairs were used.
- EMA was disabled.
- AdamW used foreach=False.
- Gradient accumulation was not enabled.
- Batch sizes above 4 were not tested.
- Benchmarks consisted of only 5–10 optimization steps.
- Training time estimates exclude data loading, validation, EMA and checkpoint overhead.
- Results establish computational feasibility, not reconstruction quality.