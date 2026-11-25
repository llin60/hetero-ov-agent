# Levers and where they come from

How to read a benchmark record before choosing: `ttft[].busy` and `decode[].busy` give
system-wide busy fractions per device over the measurement window (gpu, npu, cpu); `tpot_*`
and `tok_s` give per-step latency and aggregate throughput. Busy means the engine was occupied,
not that its compute or bandwidth was saturated: a bandwidth-bound GPU decode reads 1.0. A device
at ~1.0 while the others idle is where time goes; two devices both well below 1.0 in a pipeline
mean the hand-off or a serial dependency dominates.

## Physical facts that bound every lever

- Prefill is compute-bound: splitting it across devices can help when the second device adds
  real throughput (GPU >> NPU >> CPU here for FP16; see placement rules for measured ratios).
- Single-stream decode is memory-bandwidth-bound: CPU, GPU and NPU share one LPDDR pool, so
  splitting one stream's decode across devices does not add bandwidth. HeteroMosaic reports
  0.98-1.13x decode gains on AMD for the same reason.
- Concurrent streams as separate batch-1 requests are serialized on one GPU queue; on the
  baseline, 4 streams gave the same total tok/s as 1. Throughput gains need either a second
  device serving some streams concurrently (split backend replicas: +16.6% with the CPU), or,
  far better, batching streams into one request (`decode_batch`: weights read once per step
  for B tokens; decode@4 +279%, decode@8 6.9x on the GPU).

## Levers expressible now (HETERO backend)

| Lever | When the evidence points to it | Expected effect |
|---|---|---|
| Move the GPU/CPU cut point | pipeline plan with one device idle much of the window | balances stages for concurrent requests; single-stream latency rises with CPU share |
| Head placement | decode TPOT dominated by the head on the slower device | head on GPU avoids ~17 ms/token CPU head cost |
| GPU `PERFORMANCE_HINT=THROUGHPUT` / `NUM_STREAMS` | decode@N with N>1 is no faster than decode@1 | measured on the whole-GPU plan: decode@4 +3.0% (A/B accept) but ttft@8192 -4.3% (A/B reject), so a trade-off (trial-claude-1 round 1) |
| CPU threads / core type | CPU segment is the bottleneck | P-cores only may cut latency; more threads may help prefill |
| `prefill_chunk` | long-prompt TTFT, memory pressure | measured on the whole-GPU plan: 2048 -> ttft@8192 +4.7% (A/B accept), decode@4 unchanged (guard ok), correct across chunk boundaries (`wiki/experience/copilot-prefill-chunk-tradeoff.md`); other sizes untested |
| KV cache / inference precision | precision-bound stage | faster at a correctness cost: the check decides |

## Levers of the split backend (`backend: split`)

| Lever | When the evidence points to it | Measured so far |
|---|---|---|
| Batch concurrent streams (`decode_batch`) | decode@N, N >= 2, with batch-1 streams | GPU batch 4: decode@4 +279% (A/B accept); batch 8: decode@8 6.9x; the largest decode lever found |
| Replicate the whole model on a second device and split streams (`replicas`, `assign`) | decode@N, N >= 2, one device busy and another idle | GPU+CPU 1:1 with batch-1 streams: decode@4 +16.6%; with `decode_batch` 4 it loses at decode@4 (the GPU batch halves) |
| `assign` weights (e.g. GPU 3 : CPU 1) | per-stream rates in the bench record are very uneven | untested |
| CPU replica settings (`config`: threads, core type, precision) | CPU replica slow or hogging bandwidth | default 4 P-core threads; 16 threads slower |
| Offload MLP units to the NPU (`static_seq` variants) with a pipelined prefill | long-prompt TTFT with the GPU at busy 1.0 | 1 MLP: correct, no gain; more MLPs and larger chunks untested; precision cost grows per MLP |
| Prefill chunk size with `pipeline` | stages idle waiting in the trace | 256 costs the GPU 33%; 1024/2048 untested with NPU stages |
| Pipeline cut point between devices | trace shows one stage much longer than the other | CPU stage slower than in HETERO; cause open |

Read `hov bench --trace` timelines (ui.perfetto.dev) to see which stage replica is the critical
path; `per_stream_tok_s` in decode records shows how streams on each replica fare.

## Techniques from the references (credit, not code)

- **HeteroMosaic** (UIUC + AMD, Ryzen AI): splits each layer into stages (pre-attention, attention,
  post-attention), runs prefill as causally micro-batched chunks so chunk i+1 attends while
  chunk i runs its FFN, makes later chunks smaller (asymmetric micro-batching), and tunes
  per-stage device and split ratios from measured traces (critical-interval optimization).
  Here: the split backend runs chunked prefill as a stage pipeline (`pipeline: true`) and
  records traces for critical-path tuning; asymmetric chunk sizes are not supported yet.
- **mllm / llm.npu** (Qualcomm): static-shape int8 linears on the NPU, attention and norms on the
  CPU, fixed-size prefill chunks so NPU graphs are compiled once and reused, and scheduling that
  keeps the NPU (the critical path) busy. Here: NPU MLP stages with static variants are
  supported by the split backend and correct; NPU MLP blocks are ~2.6x slower than GPU, so only
  a share of the MLPs should go there, with chunks large enough to amortize the hand-offs.

## Self-improvement rules for the optimizer

- The playbook is `skills/ov-hetero-partition/references/placement-rules.md`, this file, and
  `wiki/`. Change them only with evidence, citing a record.
- A rule enters as "candidate" in a wiki note after one session, and moves into the placement
  rules after a second session (or an A/B) confirms it.
- At the end of a session, list in the report which rules were used, which were contradicted,
  and which new ones are proposed. A person reviews rule edits in phase A.
