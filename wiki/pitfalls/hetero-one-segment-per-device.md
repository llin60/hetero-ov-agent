---
id: pitfall.hetero.one-segment-per-device
kind: pitfall
summary: Manual HETERO affinity on Qwen3.5 compiles only when each device holds one contiguous run of units; GPU -> CPU -> GPU fails with "Model references undeclared parameters ... i64[1]".
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, Core Ultra X7 358H, Qwen3.5-2B-FP16
applies_to: [hetero, qwen3.5]
sources: [hov/graph.py, commit 1dd0783]
---

**What happens.** With affinity set per unit, HETERO compiled GPU[prelude..L11] -> CPU[L12..head]
and GPU[..L22] -> CPU[L23.mlp, head], but every placement where one device appears in two
segments failed at compile time: GPU/CPU(L12.mlp)/GPU, CPU/GPU(L12-13)/CPU, GPU/CPU(L4-7)/GPU,
CPU(prelude)/GPU(L0-11)/CPU.

**What was ruled out.**
1. Shared Constants across devices: copying them did not help.
2. Shape/mask/rope chains shared across segments: `hov/graph.py` now rebuilds them per segment,
   leaving only hidden-state edges between devices (verified by listing cross-device edges),
   and the failure remains for multi-segment placements.

The remaining cause is inside HETERO's subgraph merging: its dump
(`OPENVINO_HETERO_VISUALIZE=1`) shows hundreds of Send/Receive pairs between same-device
subgraphs on i64 shape tensors feeding ReadValue initializers.

**Workaround.** One contiguous segment per device (`hov plan validate` warns otherwise). Placements
that interleave devices need the split runtime (milestone A4).
