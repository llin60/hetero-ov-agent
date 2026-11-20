---
id: experience.gpu.copilot-prefill-chunk-tradeoff
kind: experience
summary: prefill_chunk=2048 on the whole-GPU plan lowers ttft@8192 by 4.7% (A/B accept) with decode@4 unchanged (guard ok); the decode 'reject' first reported was an A/B tool bias, and chunk-boundary correctness is now covered and passes.
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, Qwen3.5-2B-FP16, commit 20dd84e2748f130f9071e2cb874fb880460241bc
applies_to: [gpu, prefill_chunk, ttft, decode, correctness]
sources: [runs/ab/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-ttft8192-20261120T071319Z.json, runs/ab/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-decode4-20261120T071537Z.json, runs/trial-copilot-1/round-01/verdict.json, runs/trial-copilot-1/round-01/check-r01-prefill-chunk-2048.json, runs/trial-copilot-1/round-01/bench-r01-prefill-chunk-2048.json]
---

# Chunked prefill is a trade-off, not an accepted session improvement

Session `trial-copilot-1` changed only `prefill_chunk` to 2048 from the
`hetero-gpu-cpu-auto` baseline. The independent, schema-validated verdict is
`hold`: both target TTFT comparisons accept, while the concurrent-decode guard
rejects. The incumbent was not changed. Exact measurements and paired intervals
are in the verdict's cited A/B records, not reconstructed from benchmark medians:

- `runs/trial-copilot-1/round-01/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-ttft8192-20261120T063533Z.json`
- `runs/trial-copilot-1/round-01/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-ttft2048-20261120T063613Z.json`
- `runs/trial-copilot-1/round-01/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-decode4-20261120T063754Z.json`

## Interpretation and limitations

Execution remained GPU-only; the HETERO label is not heterogeneous offload.
The long-prompt result is consistent with better bounded prefill shapes, but
does not identify the mechanism. Decode's context fits within one chunk, yet
its paired guard regressed; these records do not explain why. Do not waive that
guard or repeat the unchanged candidate in search of a favorable result.

Standard correctness and fusion passed, but the checker found that every
reference prefill fits within one chunk. Scored output positions must not be
mistaken for input prompt length. Timing a multi-chunk prompt does not verify
its logits or recurrent/KV state against a reference. Boundary-covering,
session-recorded correctness needs a separate tooling task if it requires
changes to protected prompts or checker code. No such changes were made.

## Stop and future work

Stopped after this informative held round because the supported chunking
direction has both an objective trade-off and a correctness-coverage gap.
There is no evidence-backed, promotion-ready next change within this session:
unchanged throughput-hint retesting repeats an existing trade-off; CPU placement
is prefill-limited; NPU-first/static baselines fail compilation; actual parallel
offload requires the split runtime. Baseline evidence is recorded in
`runs/trial-copilot-1/report.md` and the session ledger.

Rules used: one contiguous segment per device; require standard correctness,
fusion and all objective guards; automatic GPU-first HETERO can be GPU-only.
Expectation contradicted: a chunk setting that leaves decode within one chunk
does not guarantee unchanged measured decode throughput. Proposed candidate
rule: explicitly audit input prompt lengths against chunk boundaries before
describing chunk-state correctness as verified. No placement rule was promoted
from this single trade-off experiment.
## Update after the trial (2026-11-20, written by the tool developer, not the session)

- **The decode@4 guard "reject" was a tool artifact.** A/A tests of two identical plans gave
  -0.54% (hold) and -0.66% (reject): in `hov ab` the engine compiled second ran slightly slower.
  `hov ab` now swaps the compile order halfway through the slices (two A/A runs: +0.15%, -0.24%,
  both hold), and guard metrics are judged by non-inferiority with a 2% margin
  (`configs/check.yaml` `guard_margin`).
- **Re-measured with the fixed tool:** ttft@8192 1805.4 -> 1718.7 ms, +4.70% [4.46, 4.95],
  accept; decode@4 25.00 -> 24.91 tok/s, -0.16% [-0.85, 0.53], guard ok. Under the current
  decision table this candidate is an accept.
- **Chunk-boundary correctness is now covered:** `assets/prompts.json` has a 4532-token prompt
  (`long-4k`); with prefill_chunk=2048 it runs in 3 chunks and matches the CPU-f32 reference
  (top-1 1.0, mean KL 1.5e-5 on that prompt, same as unchunked). `hov check` records report
  `coverage.max_chunks_in_one_prefill`.
- The session's own records were left unchanged.
