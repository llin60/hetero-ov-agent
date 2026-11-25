# Project status (read this first when you pick the work up)

Last updated: 2026-11-25, at v0.2.0. Update this page at the end of every stage, in the same
commit as the work.

## Where things stand

- **Goal**: agents (partitioner, executor, checker, optimizer) tune heterogeneous LLM inference
  with OpenVINO on CPU + iGPU + NPU (Intel Core Ultra X7 358H, OpenVINO 2026.3, model
  `/opt/models/Qwen3.5-2B-FP16`). Targets: long-prompt TTFT and multi-stream decode throughput.
- **Done**: phase A (skills driven by existing agents, HETERO baseline), the split backend
  (stage models, replicas, pipelined prefill, NPU MLP stages), batched decode, a hardened A/B
  tool, and three agent trials (`docs/trials/`). Milestones: `docs/roadmap.md`.
- **Best plan so far**: `plans/examples/split-gpu-batch4-chunk2048.json` (whole model on the GPU,
  streams decoded in batches of 4, prefill in 2048-token chunks). Against the GPU baseline:
  decode@4 25 -> 95 tok/s (+281%), ttft@8192 1.80 -> 1.72 s (-4.6%), ttft@2048 unchanged; found
  by Claude subagents in session `trial-claude-3`.
- **What did not pay**: HETERO automatic modes (everything lands on the GPU), CPU segments for
  prefill (15-54x slower), one NPU MLP stage (correct, no gain), GPU+CPU replicas once the GPU
  batches, the GPU THROUGHPUT hint (trade-off). Evidence: `wiki/`.

## Resuming work

- **A tuning session**: `uv run hov session next <session>` prints which role acts next, why, and
  the prompt to hand it. Give that prompt to the named agent (Copilot custom agent or Claude Code
  subagent). Switch agents between rounds, not inside one. Session state lives in
  `runs/<session>/`, which is gitignored: copy it along when moving to another machine.
- **Development**: read `AGENTS.md`, this page, `docs/roadmap.md` and the latest
  `docs/trials/*.md`. Run `uv run pytest -q` before every commit.

## Owner's standing preferences

- The skills path stays: users must be able to drive everything with existing agents (Copilot,
  Claude Code) without configuring a model. A future custom orchestrator is an extra driver, not a
  replacement.
- At the end of each stage: record progress (this page, the roadmap, trial notes, wiki), commit,
  and push to GitHub (`origin`, branch `main`; tag versions).
- Reports and trial write-ups stand alone: takeaways first, no "see the earlier report"
  references; commands and prompts in a reproduce section.
- Never stop other people's workloads on the shared GPU/NPU; wait or ask.

## Known friction

- A vLLM service shares the GPU and runs bursts that take it to 100% for minutes. `hov bench`
  and `hov ab` wait for idle devices and redo contaminated A/B slices, but long waits happen.
- Claude Code's auto mode may block `uv run hov ledger mark`; allow `uv run hov` for unattended
  sessions. Copilot asks to approve each terminal command unless allowed.
- OpenVINO behaviours the tools work around: HETERO needs one segment per device on this model,
  the GPU ignores `set_state` KV caches on requests that have not run that length, destroyed NPU
  requests break later ones (`wiki/pitfalls/`).

## Open decisions and next steps

1. A5 with Copilot on both backends (owner runs it in VS Code: optimizer agent, `/hetero-tune`).
2. A4c runtime levers, recommended order: weight compression (INT8/INT4: decode is
   bandwidth-bound, and it lets the CPU and NPU take a larger share), asymmetric prefill chunks
   (later chunks get slower as the KV cache grows), streams joining and leaving batch groups,
   static-KV attention for the NPU.
3. Phase B: a custom orchestrator with per-role model and API-key configuration, owning the loop
   (fresh read-only checker, budgets, git snapshots), plus cost model and non-LLM search baseline.
