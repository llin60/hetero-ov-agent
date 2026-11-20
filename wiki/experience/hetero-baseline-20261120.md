---
id: experience.baseline.hetero-20261120
kind: experience
summary: Baseline matrix on Qwen3.5-2B: every HETERO automatic mode runs the whole model on the GPU (TTFT@8192 ~1.80 s, ~25.5 tok/s decode for 1 or 4 streams); CPU is ~54x slower at prefill but only ~1.5x slower at decode; NPU-first and NPU-only fail on the growing KV cache.
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, Core Ultra X7 358H, Qwen3.5-2B-FP16, commit 67b8b23
applies_to: [baseline, hetero, gpu, cpu, npu]
sources: [runs/hetero-baseline/ (ledger.jsonl, bench-*.json, check-*.json, report.md)]
---

`uv run hov bench <plan> --ttft 512,2048,8192 --decode 1,4` (5 repeats, medians; decode 32
steps after a 256-token context per stream). All correct plans pass `hov check` with fusions kept.

| Plan | Ran on | ttft@512 ms | ttft@2048 ms | ttft@8192 ms | decode@1 tok/s | decode@4 tok/s |
|---|---|---|---|---|---|---|
| gpu | GPU | 105 | 414 | 1817 | 25.9 | 25.2 |
| gpu-throughput (THROUGHPUT hint) | GPU | 112 | 409 | 1814 | 25.2 | 25.9 |
| hetero-gpu-cpu-auto | GPU | 105 | 408 | 1799 | 25.8 | 25.1 |
| hetero-gpu-npu-cpu-auto | GPU | 104 | 411 | 1789 | 25.7 | 25.2 |
| hetero-pipeline-gpu-cpu (PIPELINE_PARALLEL) | GPU | 106 | 409 | 1798 | 25.9 | 25.1 |
| hetero-manual-gpu-cpu-l12 (GPU L0-11, CPU L12-23+head) | GPU+CPU | 1308 | 5683 | 27569 | 21.5 | 24.0 |
| cpu | CPU | 3920 | 18452 | 98047 | 17.7 | 17.9 |
| hetero-npu-gpu-cpu-auto | - | fails: NPU compiler "to_shape was called on a dynamic shape" | | | | |
| npu-static256 | - | fails the same way (attention mask and KV cache stay dynamic) | | | | |

Observations:
- HETERO automatic placement and PIPELINE_PARALLEL put every op on the first device that
  supports it (the GPU): no heterogeneity without manual affinity.
- Decode is bandwidth-bound on both GPU (~38 ms/token) and CPU (~56 ms/token, CPU busy only
  ~25%); 4 concurrent batch-1 streams give the same total as 1 on either device.
- In the manual GPU->CPU split, decode@4 overlaps the two halves across requests (GPU busy 0.77,
  CPU 0.81) but stays below GPU-only; prefill is dominated by the CPU half (CPU busy ~0.75).
- Since CPU decode is only ~1.5x slower than GPU decode, running different streams on GPU and
  CPU at the same time (stream-level replication) is the most promising throughput lever; it
  needs two compiled models, i.e. the split runtime, because HETERO compiles one placement.
