# hetero-ov-agent

Agent-driven tuning of heterogeneous LLM inference with OpenVINO on CPU + iGPU + NPU.

Four roles share one set of deterministic tools (`hov`) and one set of skills:

| Role | Does | Skill |
|---|---|---|
| Partitioner | turns a hypothesis into a plan: which units run on which device | `ov-hetero-partition` |
| Executor | compiles the plan, checks correctness, benchmarks it | `ov-hetero-execute` |
| Checker | re-measures with a paired A/B, guards the rules, writes the verdict | `ov-hetero-check` |
| Optimizer | chooses one change per round, keeps the loop going, writes lessons | `ov-hetero-optimize` |

The skills are driven by existing agents, GitHub Copilot custom agents (`.github/agents/`) or
Claude Code subagents (`.claude/agents/`), so no model or API key needs configuring. Two
backends: `ov` (OpenVINO, including HETERO, the baseline) and `split` (per-stage compiled models,
replicas on several devices serving streams concurrently, NPU MLP stages, pipelined prefill).
A custom orchestrator with configurable models (phase B) will be an additional driver of the
same skills, not a replacement.

## Quick start

```bash
uv sync
uv run hov env                       # devices, versions, idle load
uv run hov units | head              # partition units of the model
uv run hov plan validate plans/baseline/*.json
uv run hov run plans/baseline/gpu.json
uv run hov check plans/baseline/hetero-manual-gpu-cpu-l12.json
uv run hov bench plans/baseline/gpu.json --ttft 512,2048 --decode 1,4
```

A tuning session: `docs/protocol.md`. Plan format: `docs/plan-format.md`.
Using it from VS Code Copilot or Claude Code: `docs/drivers.md`.

## Layout

```
hov/             tools: model, units, graph (segment localization), engine, stages + split (split backend), check, bench, ab, ledger, guard, verdict, session
skills/          the methodology, one SKILL.md per task (linked into .github/.claude/.agents)
agents/roles/    role definitions; tools/gen_adapters.py renders Copilot and Claude Code agent files
plans/baseline/  the HETERO baseline matrix (protected)
plans/examples/  example split-backend plans
configs/ assets/ thresholds, protected paths, prompts, verdict schema (protected)
wiki/            pitfalls and measured experience
runs/            sessions, references, records (gitignored)
```

License: MIT (see LICENSE and NOTICE).
