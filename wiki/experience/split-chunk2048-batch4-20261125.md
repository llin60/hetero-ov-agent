---
id: experience.split.chunk2048-batch4-20261125
kind: experience
summary: prefill_chunk 2048 on the whole-GPU split plan with decode_batch 4 lowers ttft@8192 (A/B accept, 8/8 slices) with decode@4 and ttft@2048 guards ok, and chunked prefill feeding a batch group is correct; the gain matches the ov-backend result, so it comes from the bounded prefill shapes, not the backend.
status: candidate
verified_on: 2026-11-25 OpenVINO 2026.3.0, Qwen3.5-2B-FP16, commit f5b245089914b79aac828a04fab2763331bd6dff
applies_to: [split, gpu, prefill_chunk, decode_batch, ttft, correctness]
sources: [runs/trial-claude-3/round-02/verdict.json, runs/trial-claude-3/round-02/ab-r02-gpu-batch4-chunk2048-vs-r01-gpu-batch4-ttft8192-20261125T031218Z.json, runs/trial-claude-3/round-02/ab-r02-gpu-batch4-chunk2048-vs-r01-gpu-batch4-decode4-20261125T031329Z.json, runs/trial-claude-3/round-02/ab-r02-gpu-batch4-chunk2048-vs-r01-gpu-batch4-ttft2048-20261125T031413Z.json, runs/trial-claude-3/round-02/check-r02-gpu-batch4-chunk2048.json, runs/trial-claude-3/round-02/trace-r02-gpu-batch4-chunk2048-ttft8192.json]
---

# prefill_chunk 2048 carries over to the split backend with batched decode

Session `trial-claude-3` round 2 added only `"prefill_chunk": 2048` to the incumbent
`r01-gpu-batch4` (one-stage, one-GPU-replica split plan, `decode_batch` 4). Verdict: accept
(`runs/trial-claude-3/round-02/verdict.json`).

- ttft@8192: A/B accept, 8/8 slices better; the size of the gain is the same as the earlier
  ov-backend A/B (`runs/ab/ab-r01-prefill-chunk-2048-vs-hetero-gpu-cpu-auto-ttft8192-20261120T071319Z.json`).
  Exact interval: `runs/trial-claude-3/round-02/ab-r02-gpu-batch4-chunk2048-vs-r01-gpu-batch4-ttft8192-20261125T031218Z.json`.
- decode@4 and ttft@2048: guard ok, neutral (both fit in one chunk); records above.
- Correctness: `hov check` passed on the single-stream and the batched (4) path; the 4.5k-token
  `long-4k` prompt runs in 3 chunks (`coverage.max_chunks_in_one_prefill` 3) and matches the
  reference on both paths, so a stream whose prefill was chunked joins a batch group correctly
  (`runs/trial-claude-3/round-02/check-r02-gpu-batch4-chunk2048.json`).

## What the trace shows (for the next chunk-size idea)

`runs/trial-claude-3/round-02/trace-r02-gpu-batch4-chunk2048-ttft8192.json`: the four
2048-token chunks run back to back with gaps of a few ms; chunk 0 takes about as long as a
whole ttft@2048 prefill, and each later chunk is somewhat slower than the one before (attention
over the growing KV cache of the 6 full-attention layers). So chunked ttft@8192 is close to
4 x ttft@2048 plus the attention growth, which chunking cannot remove; the only part chunking
removed is the extra cost of the 8192-token shapes. Per-token prefill is also slower at 512
tokens than at 2048 (`runs/trial-claude-3/bench-gpu.json`), and 256-token chunks cost 33%
(`wiki/experience/split-backend-20261120.md`). Inference, not measured: 2048 is near the most
efficient GPU prefill shape; 4096 would save one or two ms-scale gaps but run the larger shapes
that made unchunked 8192 slower, and 1024 would split ttft@2048 into smaller, less efficient
shapes. Neither has a predicted gain; measure them only as an exploratory test.

Open: whether chunking also removes the ~2% slow state of unchunked split prefill
(`wiki/experience/split-ttft8192-run-variance-20261125.md`); round 2's A/B was consistent across
slices, one run only.
