---
id: pitfall.model.bf16-embedding-table
kind: pitfall
summary: The "FP16" Qwen3.5-2B export stores bf16 weights; Constant.get_data() returns bf16 as float16-typed raw bits, so a numpy embedding lookup must widen the bits (uint16 << 16 -> float32).
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, /opt/models/Qwen3.5-2B-FP16
applies_to: [model, qwen3.5]
sources: [hov/model.py, tests/test_model.py::test_last_token_slice_and_embedding]
---

Symptom: generation printed only spaces on every device and OpenVINO version, and the top logit
was " " for every prompt. The host embedding lookup returned values ~70x too large because the
bf16 bit patterns were read as float16. After widening, the lookup equals the exported
embeddings model bit for bit and "The capital of France is" continues with " Paris".
