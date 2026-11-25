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

## Levers available with the HETERO backend (also expressible with `split`)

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

## Split backend (`backend: split`, `docs/plan-format.md`)

| Placement | Result | Evidence |
|---|---|---|
| Any stage cut, including inside a layer (mixer / MLP) | compiles; CPU f32 chain equals the whole model bit for bit | `tests/test_model.py::test_split_stages_match_the_whole_model_bit_exactly` |
| Devices interleaved (GPU -> NPU -> GPU) | works (no one-segment limit) | `wiki/experience/split-backend-20261120.md` |
| Whole model replicated on GPU + CPU, streams 1:1 (`plans/examples/split-dp-gpu-cpu.json`) | decode@4 +16.6% vs GPU-only (A/B accept); GPU streams slow to ~10 tok/s each, CPU ~4.4: shared bandwidth caps the total near 29 tok/s | same note |
| One MLP on NPU (static [1, 256]), rest GPU, 256-token pipelined prefill | correct (mean KL 1.2e-4); ttft@8192 2.50 s vs 2.41 s GPU-only with the same chunks: no gain; NPU busy 6% | same note |
| 256-token prefill chunks on GPU (any plan) | GPU itself 33% slower than unchunked (ttft@8192 2.41 s vs 1.82 s) | same note |
| GPU L0-11 -> CPU L12-23 pipelined, 1024-token chunks | correct; slower than the HETERO version (ttft@2048 8.6 s vs 5.6 s; CPU stage busy 0.25 vs 0.74), cause not yet known | same note |
| NPU replica of a stage holding state (any mixer) | refused: `static_seq` needs a stateless stage | `hov/split.py` |
| `decode_batch` 4 / 8 on the whole-GPU plan | decode@4 25.1 -> 95.1 tok/s (+279%, A/B accept), decode@8 173 tok/s, TPOT 38 -> 42 / 46 ms; ttft@2048 unchanged (guard ok); batched logits match single streams | `wiki/experience/batched-decode-20261125.md` |
| `decode_batch` 4 with GPU + CPU replicas (1:1) | worse than GPU alone at decode@4 (52 tok/s): the split halves the GPU's batch and the CPU is slow; equal at decode@8 | same note |
| `prefill_chunk` 2048 on the whole-GPU split plan with `decode_batch` 4 | ttft@8192 faster (A/B accept, 8/8 slices; same gain as on the `ov` backend), decode@4 and ttft@2048 unchanged (guards ok); correct across 3 chunks on the single and batched paths | `runs/trial-claude-3/round-02/verdict.json`, `wiki/experience/split-chunk2048-batch4-20261125.md`, `wiki/experience/copilot-prefill-chunk-tradeoff.md` |

CPU replicas default to 4 threads on the 4 P-cores (latency hint). 16 threads (adding E-cores and
LP E-cores) was slower in a quick test (decode 11 vs 17.8 tok/s); thread count and core type are
open levers. The CPU computes in f32 from bf16 weights, so a CPU replica reads ~2x the bytes per
token of the GPU: this is what makes it compete for bandwidth.
