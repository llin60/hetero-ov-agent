---
id: pitfall.npu.static-shapes-and-limits
kind: pitfall
summary: On this NPU, subgraphs need fully static shapes (fixed batch and sequence); the GatedDeltaNet loop compiles but computes wrong values; lm_head on the NPU crashed the process; static MLP blocks are correct.
status: candidate
verified_on: 2026-11-20 OpenVINO 2026.3.0, NPU driver 1.28, Core Ultra X7 358H
applies_to: [npu, hetero, qwen3.5]
sources: [planning probe 2026-11-19, hov engine tests 2026-11-20]
---

- HETERO GPU body + NPU head with dynamic batch: "Missing upper bound for one or more nodes".
  With batch fixed to 1 and the last-token slice moved before the final norm (head input
  [1, 1, 2048]) the NPU compile killed the process with SIGFPE (exit 136).
- Layer 0 (GatedDeltaNet + MLP), stateful, static T=128 on NPU: compiles in 8.9 s, runs in
  27.7 ms vs 2.65 ms on GPU, relative error 0.106 vs CPU f32: unusable.
- MLP block of layer 12, static T=256: NPU 4.5 ms (rel. error 4e-4), GPU 1.7 ms, CPU 43 ms.
- `query_model` reports all 5344 ops supported on NPU and GPU for the dynamic model, so it says
  nothing about what will compile or be correct; probe by compiling static shapes.

Status candidate: the microbenchmarks come from a one-off probe; reproduce with the split runtime.
