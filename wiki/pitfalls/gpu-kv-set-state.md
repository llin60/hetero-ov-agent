---
id: pitfall.gpu.kv-set-state
kind: pitfall
summary: On the GPU plugin, a KV cache written with VariableState.state = tensor is ignored by the next inference unless that request has already executed a sequence of the same length; prime the request with a dummy run of that length first.
status: verified
verified_on: 2026-11-25 OpenVINO 2026.3.0, Intel Graphics [0xb080] (Xe3), Qwen3.5-2B-FP16
applies_to: [gpu, state, batching]
sources: [hov/split.py (BatchGroup._prime)]
---

Repro (whole model on GPU): prefill request A on a 5-token prompt; copy every state of A into a
fresh request B; run one decode step on both. B's logits differ from A's by up to 4.1 (and
copying the KV states changes nothing at all, while copying the GatedDeltaNet states does).
Reading the states back from B returns exactly what was set. If B first runs any 5-token prompt
and then receives A's states, its next step matches A exactly (max diff 0.0). The CPU plugin
has no such requirement. The KV cache length appears to come from the request's execution
history, not from the state tensor.
