# hetero-ov-agent

Agent-driven tuning of heterogeneous LLM inference with OpenVINO on CPU + iGPU + NPU.

Four roles share one set of deterministic tools (`hov`) and one set of skills:

| Role | Does | Skill |
|---|---|---|
| Partitioner | turns a hypothesis into a plan: which units run on which device | `ov-hetero-partition` |
| Executor | compiles the plan, checks correctness, benchmarks it | `ov-hetero-execute` |
| Checker | re-measures with a paired A/B, guards the rules, writes the verdict | `ov-hetero-check` |
| Optimizer | chooses one change per round, keeps the loop going, writes lessons | `ov-hetero-optimize` |

Phase A (now): the skills are driven by existing agents, GitHub Copilot custom agents
(`.github/agents/`) or Claude Code subagents (`.claude/agents/`), with OpenVINO HETERO as the
backend and baseline. Phase B: a custom orchestrator with configurable models and a split
runtime (per-stage compiled models, asynchronous pipelining, replicated bottleneck stages).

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
hov/             tools: model, units, graph (segment localization), engine, check, bench, ab, ledger, guard, verdict, session
skills/          the methodology, one SKILL.md per task (linked into .github/.claude/.agents)
agents/roles/    role definitions; tools/gen_adapters.py renders Copilot and Claude Code agent files
plans/baseline/  the HETERO baseline matrix (protected)
configs/ assets/ thresholds, protected paths, prompts, verdict schema (protected)
wiki/            pitfalls and measured experience
runs/            sessions, references, records (gitignored)
```

License: MIT (see LICENSE and NOTICE).
