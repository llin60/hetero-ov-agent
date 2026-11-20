# Editing agent instructions, skills and the wiki

> Adapted from kernel-harness and Evolving Infra `docs/contributing/agent-instructions.md` (MIT; see NOTICE).

Read this before changing `AGENTS.md`, a skill, or adding a rule anywhere.

## Where content goes

| Content | File |
|---|---|
| Rules for every change: environment, commands, conventions, the skill list | `AGENTS.md` (under 200 lines) |
| One directory's conventions that its code does not show | `<dir>/AGENTS.md` (under 300 lines), with `CLAUDE.md` holding `@AGENTS.md` beside it |
| A task with steps: preflight, baseline, partition, execute, check, optimize | a skill in `skills/<name>/SKILL.md` (under 500 lines) |
| What a role may do and which skills it uses | `agents/roles/<role>.md`, rendered by `tools/gen_adapters.py` |
| What went wrong before, what was measured | `wiki/pitfalls/`, `wiki/experience/` |
| How the harness works, for people | `docs/` |

`AGENTS.md` loads on every agent request and a skill when it is used, so size is context cost.
Over budget: split or remove; do not compress the prose. `tools/check_agent_files.py` checks the
budgets and runs in the test suite.

## When not to add a rule

- **Agents already do it.** Try the task without the rule first.
- **It happened once.** Record it as a `candidate` wiki note, not a rule.
- **A script can enforce it.** Prefer a check, a guard or an error message over a sentence: the
  verdict validator's cross-check of numbers against A/B records replaced "do not copy numbers by hand".
- **It repeats a doc.** Link to it.
- **It names a path that moves.** Say what to search for.
- **It contradicts another rule.** Search the guides, skills and wiki first and merge them.

A lesson moves along this path as evidence grows: a `candidate` note, a `verified` note, then a
check in the harness that the note cites.

## Skills

Skills follow the [Agent Skills specification](https://agentskills.io/specification). Start from
[`skills/SKILL_TEMPLATE.md`](../skills/SKILL_TEMPLATE.md); the checker enforces what a script can.

- **Frontmatter**: `name` equals the directory name, a verb and its object. `description` says
  what the skill does and, after "Use when", the requests it answers; "Not for ...; use `<skill>`"
  names the skill for a nearby case.
- **Sections**, in order: a one- or two-sentence summary, `## Scope`, `## Inputs`, `## Steps`,
  `## Returns`, optionally `## Pitfalls`.
- **Scope**: four lines, in order: `**Reads**`, `**Writes**` (anything else is out of scope),
  `**Never changes**`, `**Outside the repository**` (device time, installs, pushes, with their cost;
  confirmed with the owner). Paths in backticks are from the repository root and must exist; a
  `<placeholder>` part is allowed.
- **Steps**: `### 1.`, `### 2.`, ... Each ends with a `**Check**:` line: the output or file that
  shows the step worked. Exact commands where they are known; otherwise how to find the value.
- **Returns**: what the agent reports, with the evidence for each item, and the owner's decisions.
- **Pitfalls**: mistakes seen more than once, each with what to do instead.
- A skill enters the repository after a fresh agent session has followed it to the end on a real
  task; the commit message names that task.
- List the skill in `AGENTS.md` and `skills/README.md`.

GitHub Copilot finds skills through `.github/skills`, Claude Code through `.claude/skills`, Codex
through `.agents/skills`; all link to `skills/`. Write skills only in `skills/`.

## Agent role files

`agents/roles/<role>.md` holds one role: frontmatter (`name`, `description`, `tools` from
`read edit search execute`, `handoff` to the next role) and the role's instructions, which name
the skills it uses. `python tools/gen_adapters.py` renders `.github/agents/<role>.agent.md`
(Copilot custom agents) and `.claude/agents/<role>.md` (Claude Code subagents);
`tools/check_agent_files.py` fails when a rendered file is stale.

## Claims and evidence

Every claim in a commit message, a candidate record or a wiki note comes with the command that
shows it and its result, at the level it was checked (unit test, single plan, A/B, session).
Say what was not run. A fix states its root cause: what went wrong, how it was found, and why the
change removes it. A speedup is a `hov ab` decision, not two medians.
