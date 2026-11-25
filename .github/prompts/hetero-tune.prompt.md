---
description: 'Start or continue a heterogeneous OpenVINO inference tuning session (optimizer).'
agent: optimizer
---
<!-- Generated from prompts/tune-goal.md by tools/gen_adapters.py; edit the source, not this file. -->

Tune heterogeneous inference of the model in this repository on this machine (CPU + iGPU + NPU)
as the **optimizer**, following `skills/ov-hetero-optimize/SKILL.md`.

- **Session**: ${input:session}. If it exists, start with `uv run hov session next <session>`
  and resume at the step it names (hand off to that role if it is not yours). If it does not
  exist, open it with `ov-hetero-preflight`, then run `ov-hetero-baseline` to pick the incumbent.
- **Objective**: lower `ttft@8192` and `ttft@2048` (time to first token), and raise `decode@4`
  (total tokens/s over 4 concurrent streams), without regressing the other metrics. Correctness
  must pass `hov check`.
- **Verification surface**: only `hov` records under `runs/<session>/`; a speedup is a `hov ab`
  accept in a validated `verdict.json`.
- **Constraints**: one change per round; never edit `configs/`, `assets/`, `plans/baseline/`,
  `hov/`, `tests/`; never stop other workloads on the GPU/NPU.
- **Budget**: the session's round budget (default 8 rounds).
- **Stop when**: the budget is used, two consecutive rounds were held/rejected with nothing new
  learned, or no hypothesis has evidence. Then write the report (`uv run hov report <session>`)
  and wiki notes for what was learned.
