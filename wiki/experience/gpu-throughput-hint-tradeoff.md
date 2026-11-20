---
id: experience.gpu.throughput-hint-tradeoff
kind: experience
summary: On the whole-GPU plan, PERFORMANCE_HINT=THROUGHPUT raises decode@4 by 3.0% (A/B accept, 6/6 slices) but slows ttft@8192 by 4.3% (A/B reject, 6/6 slices); a trade-off, not a win.
status: candidate
verified_on: 2026-11-20 OpenVINO 2026.3.0, Qwen3.5-2B-FP16, commit 3ed5cf7
applies_to: [gpu, decode, ttft]
sources: [runs/trial-claude-1/round-01/verdict.json, runs/trial-claude-1/round-01/ab-gpu-throughput-vs-gpu-decode4-20261120T035214Z.json, runs/trial-claude-1/round-01/ab-gpu-throughput-vs-gpu-ttft8192-20261120T035338Z.json]
---

| Metric | gpu (incumbent) | + THROUGHPUT hint | Mean gain (2 SE interval) | A/B |
|---|---|---|---|---|
| decode@4 | 24.98 tok/s | 25.73 tok/s | +3.0% (+2.0% .. +4.0%) | accept |
| ttft@8192 | 1797.6 ms | 1867.3 ms | -4.3% (-7.7% .. -0.8%) | reject |

Caveat: measured before `hov ab` alternated compile order; the engine compiled second (here the
candidate) ran ~0.6% slower in A/A tests, so the decode gain is if anything understated and part
of the TTFT loss may be that bias. Re-measure before relying on the sign of the TTFT effect.

The ttft@8192 loss depended on order: 7-9% when the candidate ran right after the baseline in a
slice, 0.3-0.8% when it ran first; the baseline was stable either way. Both compiled models are
resident during `hov ab`, so the multi-stream THROUGHPUT configuration may suffer from what
ran just before. Extra GPU streams cannot add memory bandwidth, which bounds the decode gain.
