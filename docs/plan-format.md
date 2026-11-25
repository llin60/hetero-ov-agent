# Plan format (`plan.v1`)

A plan is one JSON file describing how the language model is compiled. The partitioner writes
plans to `runs/<session>/plans/<name>.json`; `uv run hov plan validate <file>` checks them.

```json
{
  "schema": "plan.v1",
  "name": "gpu-l0-15-cpu-l16-head",
  "parent": "hetero-manual-gpu-cpu-l12",
  "device": "HETERO:GPU,CPU",
  "affinity": {"default": "GPU", "rules": [{"select": ["L16-L23", "head"], "device": "CPU"}]},
  "config": {},
  "device_config": {"CPU": {"INFERENCE_NUM_THREADS": 8}},
  "prefill_chunk": null,
  "static_seq": null,
  "notes": "Move the cut 4 layers later: the CPU half was the bottleneck in round 2."
}
```

| Key | Meaning |
|---|---|
| `schema`, `name` | required; `name` is unique in the session (letters, digits, `_ . + -`) |
| `parent` | the plan this one changes (for the ledger's lineage) |
| `backend` | `ov` (default): one compiled model on one device, AUTO or HETERO. `split`: per-stage compiled models with replicas and pipelining (section below) |
| `model` | model directory; defaults to `HOV_MODEL` or `/opt/models/Qwen3.5-2B-FP16` |
| `device` | `GPU`, `CPU`, `NPU`, or `HETERO:<d1>,<d2>[,<d3>]` (priority order for automatic placement) |
| `affinity` | manual placement for HETERO: `default` device plus `rules`, applied in order (later rules win) |
| `config` | compile properties for the whole model, e.g. `{"PERFORMANCE_HINT": "THROUGHPUT"}`, `{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}` |
| `device_config` | properties per device, set with `core.set_property(device, ...)` before compiling |
| `prefill_chunk` | split the prompt into chunks of this many tokens (state carries across chunks) |
| `static_seq` | compile with a fixed sequence length: needed for NPU subgraphs; such a plan is prefill-only (TTFT with lengths that are multiples of it; no decode, no check) |

## Affinity rules

A rule is `{"select": <selector or list>, "device": D}` or `{"op_regex": <regex on op names>, "device": D}`.
Selectors name partition units (see `uv run hov units`):

| Selector | Units |
|---|---|
| `all`, `prelude`, `head` | everything; the shared shape/mask/rope work; final norm + lm_head |
| `L7`, `L7.mixer`, `L7.mlp` | both units of layer 7; its attention (linear or full) with input norm; its MLP with post-attention norm |
| `L0-L11`, `L0-L11.mlp` | a layer range, inclusive |
| `mixers:linear`, `mixers:full`, `mlps` | all mixers of one attention type; all MLPs |

The `prelude` follows the device of `L0.mixer` unless a rule names `prelude`.

Before compiling, `hov/graph.py` gives every device segment (a maximal run of units on one
device) its own copy of the shared shape, mask and rope computation, so that only the hidden
state crosses a cut. The engine slices the last position before the final norm, so the head
sees `[1, T=1, hidden]`; for plans that use the NPU or `static_seq` it also fixes the batch (and
the sequence length) of the inputs and state variables to static values.

## What compiles today (OpenVINO 2026.3, this model)

- HETERO: each device must form **one contiguous segment**. GPU -> CPU works; GPU -> CPU -> GPU
  fails ("Model references undeclared parameters"); `hov plan validate` warns. The split
  backend has no such limit.
- NPU subgraphs need static shapes (`static_seq`), and the NPU computes the GatedDeltaNet loop
  wrongly; lm_head on the NPU crashed the process. See `wiki/pitfalls/`.
- `op_regex` rules can split a unit across devices; the localization pass does not cover such
  cuts, so expect compile failures.

## Split backend (`"backend": "split"`)

The model is cut into stages, each compiled separately, so devices can interleave freely and
work concurrently. Examples: `plans/examples/split-*.json`.

```json
{
  "schema": "plan.v1", "name": "r03-dp-gpu3-cpu1", "backend": "split",
  "prefill_chunk": 1024, "pipeline": true,
  "stages": [
    {"id": "front", "select": ["L0-L11", "L12.mixer"], "replicas": [{"device": "GPU"}]},
    {"id": "mlp12", "select": "L12.mlp", "replicas": [{"device": "NPU", "static_seq": [1, 1024]}]},
    {"id": "back", "select": ["L13-L23", "head"],
     "replicas": [{"device": "GPU"}, {"device": "CPU", "config": {"INFERENCE_NUM_THREADS": 4}}],
     "assign": [3, 1]}
  ]
}
```

| Key | Meaning |
|---|---|
| `stages[]` | in execution order; their selectors must tile all units without gaps (`prelude` joins the first stage) |
| `stages[].replicas` | one compiled copy of the stage per entry: `device`, optional compile `config`, optional `static_seq` |
| `stages[].assign` | integer weight per replica: streams are spread by weighted round robin and pinned for life (a request holds that stage's state) |
| `replicas[].static_seq` | list of static token counts (e.g. `[1, 256]`): compiled variants for a static-shape device; inputs are padded to the smallest variant that fits. Only for stateless stages (MLP units), the only kind the NPU computes correctly |
| `pipeline` | `true`: a chunked prefill runs as a pipeline, stage s on chunk k+1 while stage s+1 works on chunk k |
| `prefill_chunk` | chunk size; with NPU stages it must be one of the stage's `static_seq` values (or smaller) |
| `decode_batch` | streams pinned to the same replicas decode together in groups of up to this many rows (one request per stage with B rows; weights are read once per step for B tokens). Each stream still prefills alone; joining a group copies its state in (KV caches left-padded, masked per row). NPU MLP stages see the B rows as tokens, so a `static_seq` value >= B is needed |
| `config`, `device_config` | as for `ov`; a replica's `config` overrides `config` |

How it runs: one thread per stream (or per batch group); a decode step runs the stages in order
on the pinned replicas; different streams or groups run at the same time, so replicas on
different devices serve them in parallel (stream-level data parallelism). `hov check` checks every replica
of every stage (`per_path` in the record); `hov bench --trace` writes a Chrome trace per metric
(open in ui.perfetto.dev) with one track per stage replica.
