---
id: experience.split.first-results-20261120
kind: experience
summary: First split-backend measurements on Qwen3.5-2B: GPU+CPU stream-level replication gives decode@4 +16.6% (A/B accept) up to a shared-bandwidth ceiling near 29 tok/s; one NPU MLP stage is correct but gives no TTFT gain; a pipelined GPU->CPU split is slower than its HETERO equivalent.
status: candidate
verified_on: 2026-11-20 OpenVINO 2026.3.0, Core Ultra X7 358H, Qwen3.5-2B-FP16
applies_to: [split, gpu, cpu, npu, decode, ttft]
sources: [runs/ab/ab-dp-gpu-cpu-vs-gpu-decode4-20261120T075507Z.json, runs/traces/trace-npu-mlp12-ttft8192.json, plans/examples/]
---

Decode throughput here counts all tokens finished while the slowest stream completes 32 steps
(the definition `hov bench` uses since this note; single-device numbers are unchanged by it).

| decode@N, tok/s | gpu | split-dp-gpu-cpu (GPU + CPU replicas, 1:1) |
|---|---|---|
| 1 | 25.8 | 25.8 (stream on GPU) |
| 2 | 25.9 | 28.5 (GPU 20.2 + CPU 8.5) |
| 4 | 25.0 | 29.2 (GPU 2 x 10.3 + CPU 2 x 4.4) |
| 8 | 25.0 | 29.2 |

A/B decode@4: 24.94 -> 29.08 tok/s, +16.6% [16.0, 17.2], accept. Alone, the CPU decodes at 17.7
tok/s; next to the GPU it gets ~8.5 and slows the GPU from ~26 to ~20: both are bandwidth-bound
on one LPDDR pool, and the CPU computes in f32 from bf16 weights (twice the bytes per token).

NPU MLP offload (`plans/examples/split-npu-mlp12.json`: L12.mlp on NPU, static [1, 256]):
correct (mean KL 1.2e-4 over all prompts, top-1 1.0); ttft@8192 2.50 s vs 2.41 s for GPU-only
with the same 256-token chunks (and 1.82 s unchunked); NPU busy 6%. The trace shows NPU work
overlapping GPU work, so the pipeline runs; one MLP is simply too small a share, and 256-token
chunks cost the GPU 33%.

Pipelined GPU[L0-11] -> CPU[L12-23+head], 1024-token chunks: correct across 5 chunks; ttft@2048
8.6 s vs 5.6 s for the HETERO split; decode@4 21.1 vs 24.0 tok/s. The CPU stage shows busy 0.25
(4 P-core threads, the CPU plugin default under the latency hint) vs 0.74 inside HETERO; why
HETERO's CPU subgraph runs wider is not yet known. 16 CPU threads made a CPU-only plan slower
(decode 11 vs 17.8 tok/s).
