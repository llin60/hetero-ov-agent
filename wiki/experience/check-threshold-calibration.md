---
id: experience.check.threshold-calibration
kind: experience
summary: Teacher-forced comparison against the CPU-f32 reference gives mean KL 2.5e-6 for whole-model GPU, 1.7e-8 for default CPU and 2.9e-5 for a GPU->CPU HETERO split; thresholds are top-1 >= 0.97 and mean KL <= 1e-3.
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, Qwen3.5-2B-FP16, assets/prompts.json (4 prompts x 32 forced tokens)
applies_to: [check]
sources: [runs/ref/, configs/check.yaml]
---

| Plan | top-1 agreement | mean KL | max KL |
|---|---|---|---|
| GPU (FP16 compute) | 0.992 (1 near-tie flip in 128, code prompt) | 2.5e-6 | 2.6e-5 |
| CPU default | 1.000 | 1.7e-8 | 4.6e-7 |
| HETERO GPU[L0-11] -> CPU[L12-23+head] | 1.000 | 2.9e-5 | 2.7e-4 |

The KL limit leaves ~30x headroom over the worst real plan and is far below what a wrong
kernel produces (the NPU GatedDeltaNet error of 0.1 relative would be orders of magnitude above).
The reference must pin `INFERENCE_PRECISION_HINT=f32` and `KV_CACHE_PRECISION=f32` on CPU;
the CPU default KV precision otherwise adds ~2e-2 relative logit error (planning probe).
