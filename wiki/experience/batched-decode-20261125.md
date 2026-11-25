---
id: experience.split.batched-decode-20261125
kind: experience
summary: Decoding concurrent streams as one batched request (split backend decode_batch) raises GPU decode throughput 3.8x at 4 streams and 6.9x at 8 with ~10-20% higher per-token latency; GPU+CPU replication stops paying once the GPU batches.
status: verified
verified_on: 2026-11-25 OpenVINO 2026.3.0, Core Ultra X7 358H, Qwen3.5-2B-FP16
applies_to: [split, gpu, cpu, decode]
sources: [runs/ab/ab-gpu-b4-vs-gpu-decode4-20261125T021628Z.json, runs/ab/ab-gpu-b4-vs-gpu-ttft2048-20261125T021709Z.json, tests/test_model.py::test_batch_group_matches_single_streams]
---

`hov bench --decode 1,4,8,16` (32 steps after 256-token contexts):

| decode@N tok/s (TPOT ms) | gpu, batch-1 streams | split, decode_batch 4 | split, decode_batch 8 | GPU+CPU replicas 1:1, decode_batch 4 |
|---|---|---|---|---|
| 1 | 25.8 (38.7) | 25.8 | 26.0 | 25.9 |
| 4 | 25.0 | 94.1 (42.4) | 95.2 | 52.4 (two groups of 2) |
| 8 | 25.0 | 96.3 (two groups of 4) | 173.1 (46.1) | 97.8 |
| 16 | - | 92.8 | 176.1 | 101.1 |

A/B decode@4, gpu vs decode_batch 4: 25.07 -> 95.07 tok/s, +279% [276, 283], accept;
ttft@2048 +0.3% [-0.2, 0.9], guard ok (streams still prefill alone).

Correctness: `hov check` decodes the five reference prompts (22 to 4532 tokens) in batch groups
after prefilling them alone; mean KL 4e-6, the same as single streams. On CPU f32 a padded batch
equals single streams to 1e-4 (test). Batch decode is bandwidth-bound like batch-1 decode, but
reads the weights once per B tokens, so throughput grows almost linearly until compute shows up
(B=8: TPOT +19%).

Two OpenVINO behaviours shape the implementation (`wiki/pitfalls/gpu-kv-set-state.md`): a GPU
request ignores a KV cache set with `set_state` unless it has already run a sequence of that
length, so a batch group primes each GPU stage once on zeros before merging states.
