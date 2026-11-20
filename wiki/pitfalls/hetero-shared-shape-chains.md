---
id: pitfall.hetero.shared-shape-chains
kind: pitfall
summary: Qwen3.5 computes mask, rope and reshape targets once (from layer 0/3 tensors and the key.0 state) and every later layer reads them; a HETERO cut must rebuild these chains per segment or compilation fails.
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, Qwen3.5-2B-FP16
applies_to: [hetero, split, qwen3.5]
sources: [hov/graph.py, tests/test_model.py::test_localize_leaves_only_hidden_and_inputs]
---

Cross-unit ShapeOf reads in the exported graph: ShapeOf(layer-0 linear-attention Transpose)
feeds reshape targets of all linear-attention layers; ShapeOf(beam-gathered `key.0` state of
layer 3) gives past length to the causal mask; rope cos/sin are built in layer 3; one
ShapeOf(inputs_embeds) sits in layer 14.

Fixes in `hov/graph.py`, applied before compiling a HETERO plan:
- rebuild every cheap cross-segment producer chain (shape arithmetic, mask, rope; no state,
  Loop, SDPA or hidden-size activation) inside the consuming segment;
- point a ShapeOf of another segment's activation or state at the homologous tensor of the
  first local layer of the same kind (same friendly name with the layer index replaced, or the
  same-kind state);
- point ShapeOf(inputs_embeds) in a later segment at the hidden state entering that segment
  (HETERO otherwise reports "undeclared parameters: inputs_embeds").

Result: a GPU[L0-11] -> CPU[L12-23+head] plan compiles, keeps GatedDeltaNet=18 and SDPA=6 fusions
and matches the CPU-f32 reference (top-1 1.0, mean KL 2.9e-5). Passing the side tensors as
extra inputs instead is numerically correct but breaks CPU fusions (TensorIterator instead of
GatedDeltaNet, MatMul instead of SDPA), per the planning probe on 2026-11-19.
