# Roadmap

## Phase A: skills driven by existing agents, HETERO as backend and baseline

| Milestone | Content | Status |
|---|---|---|
| A0 | uv project, ported stats/template/linter from kernel-harness | done (1dd0783) |
| A1 | `hov` tools: units, segment localization, HETERO engine, check, bench, A/B, ledger, guard, verdict, sessions; HETERO baseline matrix | done (1dd0783, 67b8b23); baseline in `runs/hetero-baseline/` |
| A2 | six skills, four roles rendered for Copilot and Claude Code, goal prompt, protocol docs, wiki pitfalls | done (67b8b23) |
| A3 | Trial 1: Copilot (and Claude Code) run rounds with the HETERO backend | done: `docs/trials/2026-11-20-claude-subagents-smoke.md`, `docs/trials/2026-11-20-copilot.md` |
| A4 | split runtime: per-segment compiled models (`hov/graph.py` already isolates segments), async pipelined prefill chunks, concurrent streams across devices, replicated bottleneck stages, chrome-trace timeline; NPU MLP offload with static chunks | planned |
| A5 | Trial 2: both backends, Copilot vs Claude Code | planned |

What A3 measures: final incumbent vs best baseline per target metric (A/B records), correctness,
rounds used, manual interventions per round, failure modes of the skills (where an agent left
the protocol), and which skill text had to change.

## Phase B: custom agents

- Orchestrator that owns the loop (hmz-style flow or own code): persistent optimizer, fresh
  read-only checker with structured verdict, budgets, git snapshot per round, fake-agent tests.
- Per-role model/provider/API-key configuration (Anthropic or OpenAI-compatible, including local
  servers); MCP server exposing the `hov` tools to Copilot and Claude Code.
- Optimizer support: per-unit profiles and a cost model with a discrete-event simulator
  (unified-memory bandwidth contention), a non-LLM search baseline (same budget), and RSI levels:
  plan search, cost-model recalibration (held-out error gate), playbook edits gated by
  improvement per measurement across seeded episodes.

## Known limits to revisit

- HETERO: one contiguous segment per device on this model (`wiki/pitfalls/hetero-one-segment-per-device.md`).
- NPU: static shapes only; GatedDeltaNet wrong; lm_head crash (`wiki/pitfalls/npu-static-shapes-and-limits.md`).
- Concurrent batch-1 streams do not batch: decode@4 equals decode@1 on the GPU; real batching
  of streams is a split-runtime feature.
