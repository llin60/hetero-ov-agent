---
id: pitfall.measure.external-gpu-load-during-ab
kind: pitfall
summary: Another workload on the shared GPU (a vLLM service) that starts after hov ab's first quiet check shifts results by several percent; an A/A test of identical plans rejected at -8.0% on ttft@8192 under such load and held (+0.14%, +0.26%) once the GPU was free. hov ab now checks quiet before and after every slice and redoes contaminated slices.
status: verified
verified_on: 2026-11-25 OpenVINO 2026.3.0, Core Ultra X7 358H; vLLM service sharing the GPU
applies_to: [ab, gpu, measurement]
sources: [runs/ab/ab-gpu-b-vs-gpu-ttft8192-20261125T024310Z.json, runs/ab/ab-gpu-b-vs-gpu-ttft8192-20261125T024628Z.json, runs/ab/ab-gpu-vs-gpu-b-ttft8192-*.json, runs/trial-claude-2/round-01/verdict.json]
---

Session `trial-claude-2` round 1 (`decode_batch` 4 on the GPU) got decode@4 +281.7% (accept) but a
ttft@8192 guard "regressed" at -8.1%; its checker saw the GPU at 100% from a vLLM service between
runs and had A/B starts refused. The same -8% appeared in an A/A test (two identical GPU plans)
run in that period, with the slow side fixed for the whole run. After the owner confirmed the
service was idle, the A/A test held in both argument orders. Treat that round's TTFT guard
verdicts as contaminated, not as a property of `decode_batch`: in earlier quiet measurements the
batched plan's ttft@2048 guard was ok, and its solo bench showed ttft@8192 1810 ms vs 1817 ms.

Since this note `hov ab` waits for idle devices before every slice, checks again right after
it, and redoes a slice followed by foreign load (`discarded_slices` in the record).
