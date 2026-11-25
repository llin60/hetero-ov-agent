# Driving the agents

The same skills, role definitions and tools work with each agent runtime. The loop state is on
disk (`docs/protocol.md`), so a session can switch runtimes between rounds.

## GitHub Copilot in VS Code

Copilot reads, from the repository root opened as the workspace:

- `AGENTS.md` (always-on instructions);
- `.github/skills/*/SKILL.md` (agent skills; enable `chat.useAgentSkills` if your VS Code version
  has the setting);
- `.github/agents/*.agent.md` (custom agents: optimizer, partitioner, executor, checker, each with
  a tool list and a handoff button to the next role);
- `.github/prompts/hetero-tune.prompt.md` (run it as `/hetero-tune` in chat).

A round in Copilot:

1. Pick the **optimizer** agent in the chat agent picker and run `/hetero-tune` with a session
   name, or ask it to continue a session.
2. When it has written the hypothesis, click **Write the plan for this hypothesis** (switches to
   the partitioner with the prompt filled in), then **Check and benchmark this plan** (executor),
   then **Verify this round** (checker), then **Plan the next round** (optimizer).
3. Use a fresh chat for the checker if the earlier conversation is long: it must judge from files.

Copilot may also run the other agents as subagents (the optimizer has the `agent` tool), which
removes the clicks but puts all roles under one conversation; prefer the handoffs while
evaluating the skills, because the number of manual interventions is one of the things we
measure. If VS Code warns about an unknown tool name in an agent file, adjust the mapping in
`tools/gen_adapters.py` (`COPILOT_TOOLS`) and regenerate; tool names have changed between
Copilot releases.

Terminal commands need approval in Copilot unless allowed; allow `uv run hov` and `uv run pytest`
for the workspace to avoid a prompt per step.

## Claude Code (VS Code extension or CLI)

Claude Code reads `CLAUDE.md` (which imports `AGENTS.md`), `.claude/skills/` and
`.claude/agents/` (subagents). Start with `/hetero-tune <session>`; the optimizer delegates to the
`partitioner`, `executor` and `checker` subagents by name, and each subagent starts with a fresh
context, which is what the checker needs.

## Handing a session to another agent

All loop state is in `runs/<session>/`, so any runtime can continue any session:

```bash
uv run hov session next <session>
```

prints the next role (optimizer, partitioner, executor or checker), why, and the handoff prompt.
Select that agent (Copilot agent picker, or a Claude Code subagent by name) and give it the
prompt. Hand over between rounds when you can; mid-round works too because the command reads
which records exist. For the state of the project as a whole, see `docs/status.md`.

## Custom agents (phase B)

A custom orchestrator will drive the same roles headlessly: code owns the loop, the checker runs
fresh and read-only with a structured verdict, models and API keys are configured per role. The
role definitions in `agents/roles/` and the skills stay the source of truth.

## Editing roles

Edit `agents/roles/<role>.md` or `prompts/tune-goal.md`, then `python tools/gen_adapters.py`.
`uv run pytest -q` fails if a rendered file is stale.
