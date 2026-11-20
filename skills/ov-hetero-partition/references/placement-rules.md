# Placement rules and levers (Qwen3.5-2B, OpenVINO 2026.3, Panther Lake)

Each rule names its evidence. "fails" = does not compile or run; "wrong" = runs with bad numbers;
"slow" = measured slower. Update this file only with evidence (a session record or a wiki note).

## Model structure

- 24 layers: three GatedDeltaNet (linear attention, recurrent state, a Loop per layer) then one
  full-attention layer (SDPA with a growing KV cache), repeated six times. Full attention is at
  layers 3, 7, 11, 15, 19, 23 (`mixers:full`).
- Per-layer weights: mixer 40 MB (linear) / 28 MB (full), MLP 72 MB; head 970 MB (tied lm_head).
  Weights are bf16; GPU/NPU compute in f16, the CPU in f32 (no AMX on this CPU).
- Only the hidden state `[1, T, 2048]` crosses a cut once the engine has localized each segment.

## What compiles

| Placement | Result | Evidence |
|---|---|---|
| Whole model on GPU or CPU | works; fusions GatedDeltaNet=18, SDPA=6 kept | `wiki/experience/hetero-baseline-20261120.md` |
| HETERO, each device one contiguous segment (e.g. GPU L0-11 -> CPU L12-23+head) | works, fusions kept, top-1 1.0 vs reference | `wiki/pitfalls/hetero-one-segment-per-device.md` |
| HETERO, a device in two segments (GPU -> CPU -> GPU) | fails: "Model references undeclared parameters ... i64[1]" | same note |
| HETERO automatic or PIPELINE_PARALLEL, GPU listed first | runs everything on the GPU (same numbers as GPU-only) | `wiki/experience/hetero-baseline-20261120.md` |
| HETERO automatic with NPU first, or whole model on NPU with `static_seq` | fails: NPU compiler "to_shape was called on a dynamic shape" (mask and KV cache stay dynamic) | same note |
| lm_head on NPU (GPU body) | fails: process killed (SIGFPE) during NPU compile | `wiki/pitfalls/npu-static-shapes-and-limits.md` |
| GatedDeltaNet layer on NPU (static T=128) | wrong (rel. error 0.1) and 10x slower than GPU | `wiki/pitfalls/npu-static-shapes-and-limits.md` |
| MLP block on NPU (static T=256) | correct (rel. error 4e-4); 4.5 ms vs GPU 1.7 ms vs CPU 43 ms | same note |

## Measured device ratios (whole model, FP16/bf16 weights)

| | GPU | CPU | ratio |
|---|---|---|---|
| ttft@8192 | 1.82 s | 98.0 s | CPU 54x slower |
| decode@1 | 25.9 tok/s | 17.7 tok/s | CPU 1.46x slower |

Source: `wiki/experience/hetero-baseline-20261120.md`.

## Levers available with the HETERO backend

- **Cut point** of a GPU -> CPU (or CPU -> GPU) pipeline: which layers run where. The CPU is
  15-25x slower than the GPU for FP16 prefill, so CPU segments only pay off when the GPU is the
  bottleneck for concurrent streams.
- **Head placement**: head on CPU costs ~17 ms/token at decode (CPU reads ~2 GB of f32 weights).
- **Device properties** (`device_config`):
  - GPU: `PERFORMANCE_HINT` (LATENCY/THROUGHPUT), `NUM_STREAMS`, `INFERENCE_PRECISION_HINT`,
    `KV_CACHE_PRECISION`, `GPU_ENABLE_SDPA_OPTIMIZATION`.
  - CPU: `INFERENCE_NUM_THREADS`, `NUM_STREAMS`, `SCHEDULING_CORE_TYPE` (ANY_CORE/PCORE_ONLY/ECORE_ONLY),
    `ENABLE_HYPER_THREADING`, `KV_CACHE_PRECISION`, `INFERENCE_PRECISION_HINT`.
  - Check a property exists for the device first: unknown keys fail compilation.
- **Whole-model compile properties** (`config`): `PERFORMANCE_HINT`, `MODEL_DISTRIBUTION_POLICY`.
- **Prefill chunking** (`prefill_chunk`): bounds memory and changes kernel shapes for long prompts.
- **Static shapes** (`static_seq`): required for any NPU subgraph; makes the plan prefill-only.

## Not available until the split runtime (milestone A4)

Pipelining prefill chunks across devices, running different streams on different devices at the
same time, replicating a bottleneck stage on several devices, NPU-only MLP offload with the rest
on GPU. If a hypothesis needs one of these, record it as such in the hypothesis and pick a
HETERO-expressible variant or stop.
