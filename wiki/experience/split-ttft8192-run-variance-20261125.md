---
id: experience.split.ttft8192-run-variance-20261125
kind: experience
summary: A one-stage, one-GPU-replica split plan sometimes runs an unchunked 8192-token prefill about 2% slower for a whole hov ab run, on quiet devices; rerun a ttft@8192 A/B that comes out about 2% off before blaming the change.
status: candidate
verified_on: 2026-11-25 OpenVINO 2026.3.0, Qwen3.5-2B-FP16, commit f5b245089914b79aac828a04fab2763331bd6dff
applies_to: [split, gpu, ttft, ab]
sources: [runs/trial-claude-3/round-01/ab-r01-gpu-batch4-vs-gpu-ttft8192-20261125T025817Z.json, runs/trial-claude-3/round-01/ab-r01-gpu-batch4-vs-gpu-ttft8192-20261125T030242Z.json, runs/trial-claude-3/round-01/verdict.json]
---

# Split-backend ttft@8192 can shift by about 2% between A/B runs

In session `trial-claude-3` round 1 the candidate `r01-gpu-batch4` (whole model on the GPU as a
one-stage split plan, `decode_batch` 4, unchunked prefill) was A/B'd twice on ttft@8192 against
`gpu` (`ov` backend), both runs with quiet devices before every slice and no discarded slices:

- 8 slices: guard inconclusive, all 8 slices worse
  (`runs/trial-claude-3/round-01/ab-r01-gpu-batch4-vs-gpu-ttft8192-20261125T025817Z.json`).
- 16 slices, minutes later: guard ok, 11 of 16 slices better
  (`runs/trial-claude-3/round-01/ab-r01-gpu-batch4-vs-gpu-ttft8192-20261125T030242Z.json`).

Exact means and intervals are in the records. The checker found the run-level difference in the
candidate's slices, not the baseline's (`runs/trial-claude-3/round-01/verdict.json` notes), so
the split plan, per process or per compilation, can land in a slower state for long unchunked
prefill. The cause is not known; foreign GPU load was ruled out by the quiet checks.

Use: when a ttft@8192 A/B between plans that use the split backend is off by about 2% (in
either direction), rerun it with more slices before attributing the difference to the change.
Effects much larger than 2% (such as `prefill_chunk` 2048's +4.7% on the `ov` backend,
`wiki/experience/copilot-prefill-chunk-tradeoff.md`) are not explained by this.

Open: whether chunked prefill (bounded shapes) removes the slow state; one session only, so
candidate.
