# Agent instructions

**Picking the work up?** Read `docs/status.md` first (state, best results, owner's preferences,
next steps). For a tuning session, `uv run hov session next <session>` names the next role.

This repo tunes heterogeneous LLM inference with OpenVINO on one machine (CPU + iGPU + NPU).
Agents play four roles: **partitioner** (writes plans), **executor** (compiles and runs them),
**checker** (verifies correctness and measurements, writes the verdict) and **optimizer**
(chooses the next hypothesis and improves the playbook). You may be **developing the tools**
or **running a tuning session**. Both follow these rules.

## Environment

- Python via uv: `uv sync`, then `uv run hov ...`, `uv run pytest -q`. A warning about
  `VIRTUAL_ENV` not matching `.venv` is harmless.
- Model: `/opt/models/Qwen3.5-2B-FP16` (override with `HOV_MODEL`). Text path only; weights are bf16.
- Devices: `uv run hov env` lists them and the idle load. GPU/NPU are shared with other services
  on this machine: measurements refuse to run when another workload is busy. Do not stop other
  people's services; ask their owner.

## Tools (all print JSON; `--session <name>` records results in the session)

| Command | Use it to |
|---|---|
| `hov units` | see the partition units (prelude, L{n}.mixer, L{n}.mlp, head) and selector syntax |
| `hov plan validate <plan>...` | check plan files and see their device segments |
| `hov run <plan>` | smoke-test a plan by generating text |
| `hov check <plan>` | correctness vs the CPU-f32 reference, execution devices, fused kernels |
| `hov bench <plan>` | TTFT (`ttft@N`) and multi-stream decode (`decode@N`); `--trace` for split plans |
| `hov ab <base> <cand> --metric M` | accept/reject/hold a candidate (paired slices, 2 SE) |
| `hov session new/status/next`, `hov round new` | open a session and its rounds; `next`: who acts next and the handoff prompt |
| `hov guard <session>` | protected files untouched, ledger intact |
| `hov verdict validate <file>` | check a verdict against the schema and its evidence |
| `hov ledger show/mark <session>`, `hov report <session>` | results table, decisions, final report |

Plan format (backends `ov` and `split`): `docs/plan-format.md`; example split plans in
`plans/examples/`. Session and round files: `docs/protocol.md`.

## Tuning sessions (read docs/protocol.md)

- One session per task: `uv run hov session new <name> --rounds N --incumbent <plan>`.
- One change per round. The optimizer writes `round-NN/hypothesis.md`, the partitioner the plan
  in `runs/<session>/plans/`, the executor runs check and bench, the checker re-runs A/B and
  writes `round-NN/verdict.json` (`assets/verdict.schema.json`).
- Numbers come only from tool output recorded with `--session` (or `hov ab` records in
  `runs/ab/`). A number restated in a hypothesis or note sits next to the record path it came
  from; never write a measurement that no record contains.
- A speedup is a `hov ab` accept, never two separately measured medians.
- A candidate that fails `hov check` (correctness or fusion) is rejected whatever its speed.
- Stop when the round budget is used, two rounds in a row end in hold/reject with no new
  evidence, or there is no defensible next hypothesis. Then `uv run hov report <session>`.

## Protected (configs/protected.txt; `hov guard` enforces it)

The checker, benchmark, statistics, ledger and session code, `configs/`, `assets/`,
`plans/baseline/` and `tests/`. A tuning session never edits them; if one looks wrong, stop and
say so. Developing the tools is a separate task with its own commits.

## Knowledge

- `wiki/pitfalls/`: what failed before and why (read before writing a plan).
- `wiki/experience/`: measured lessons. New notes start `status: candidate`; `verified` needs a
  reproducible record (a session record or an A/B record in `runs/ab/`); contradicted notes
  become `refuted` and stay.
- References the techniques come from (cite, do not copy code): HeteroMosaic (AMD Ryzen AI:
  per-layer stages, causal micro-batched prefill), mllm / llm.npu (Qualcomm: static-shape
  linears on NPU, attention on CPU, chunk-sharing graphs, NPU-first scheduling).

## Skills

Skills live in `skills/` (linked as `.github/skills`, `.claude/skills`, `.agents/skills`); read a
skill's `SKILL.md` and follow it. Rules for writing them: `docs/agent-files.md`.

| Skill | Use it to |
|---|---|
| [`ov-hetero-preflight`](skills/ov-hetero-preflight/SKILL.md) | check the machine and open a session |
| [`ov-hetero-baseline`](skills/ov-hetero-baseline/SKILL.md) | measure the baseline plan matrix and pick the incumbent |
| [`ov-hetero-partition`](skills/ov-hetero-partition/SKILL.md) | turn a hypothesis into a valid plan (partitioner) |
| [`ov-hetero-execute`](skills/ov-hetero-execute/SKILL.md) | compile, check and benchmark a plan (executor) |
| [`ov-hetero-check`](skills/ov-hetero-check/SKILL.md) | verify a round and write the verdict (checker) |
| [`ov-hetero-optimize`](skills/ov-hetero-optimize/SKILL.md) | run the tuning loop and choose hypotheses (optimizer) |

Agent role files (Copilot `.github/agents/`, Claude Code `.claude/agents/`) are generated from
`agents/roles/` by `python tools/gen_adapters.py`; edit the source, not the copies.

## Code conventions

- Tools are deterministic and print JSON; judgment belongs to the agent.
- A compile or run failure is a recorded result (`error` in the ledger), not a crash.
- Model-specific graph knowledge lives in `hov/units.py`, `hov/graph.py` and the wiki.
- Run `uv run pytest -q` before every commit (it also runs `tools/check_agent_files.py`).
- At the end of a stage, update `docs/status.md` and `docs/roadmap.md` in the same commit, then
  push to `origin main`.
