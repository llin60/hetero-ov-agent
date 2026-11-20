#!/usr/bin/env python3
"""Render agent role files and the tuning prompt for each agent runtime from one source.

    python tools/gen_adapters.py          # write the rendered files
    python tools/gen_adapters.py --check  # exit 1 if any rendered file is stale

Sources: agents/roles/<role>.md (frontmatter + instructions) and prompts/tune-goal.md.
Rendered: .github/agents/<role>.agent.md (GitHub Copilot custom agents, with handoff buttons),
.claude/agents/<role>.md (Claude Code subagents), .github/prompts/hetero-tune.prompt.md (Copilot
prompt file) and .claude/commands/hetero-tune.md (Claude Code slash command).

Role frontmatter, one `key: value` per line: name, description, tools (comma list of read, edit,
search, execute, agent), handoff_agent, handoff_label, handoff_prompt (optional).
Standard library only: tools/check_agent_files.py imports this module.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNER = "<!-- Generated from {src} by tools/gen_adapters.py; edit the source, not this file. -->"
COPILOT_TOOLS = {"read": ["read"], "search": ["search"], "edit": ["edit"], "execute": ["execute"],
                 "agent": ["agent"]}
CLAUDE_TOOLS = {"read": ["Read"], "search": ["Grep", "Glob"], "edit": ["Edit", "Write"], "execute": ["Bash"],
                "agent": ["Task"]}


def parse(path: Path) -> tuple[dict, str]:
    text = path.read_text()
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    if not m:
        raise ValueError(f"{path}: no frontmatter")
    meta = dict(re.findall(r"^(\w+):\s*(.*)$", m.group(1), re.M))
    meta["tools"] = [t.strip() for t in meta.get("tools", "").split(",") if t.strip()]
    unknown = set(meta["tools"]) - set(COPILOT_TOOLS)
    if unknown:
        raise ValueError(f"{path}: unknown tools {sorted(unknown)}")
    return meta, m.group(2).strip() + "\n"


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def copilot_agent(meta: dict, body: str, src: str) -> str:
    tools = [t for k in meta["tools"] for t in COPILOT_TOOLS[k]]
    lines = ["---", f"description: {_q(meta['description'])}", f"tools: [{', '.join(_q(t) for t in tools)}]"]
    if meta.get("handoff_agent"):
        lines += ["handoffs:", f"  - label: {_q(meta['handoff_label'])}", f"    agent: {meta['handoff_agent']}",
                  f"    prompt: {_q(meta['handoff_prompt'])}", "    send: false"]
    lines += ["---", BANNER.format(src=src), "", body]
    return "\n".join(lines)


def claude_agent(meta: dict, body: str, src: str) -> str:
    tools = [t for k in meta["tools"] for t in CLAUDE_TOOLS[k]]
    out = ["---", f"name: {meta['name']}", f"description: {meta['description']}", f"tools: {', '.join(tools)}",
           "---", BANNER.format(src=src), "", body]
    if meta.get("handoff_agent"):
        out += ["", f"When you finish, say so and name the next step: the `{meta['handoff_agent']}` agent, "
                    f"with the instruction \"{meta['handoff_prompt']}\""]
    return "\n".join(out) + ("\n" if not out[-1].endswith("\n") else "")


def copilot_prompt(meta: dict, body: str, src: str) -> str:
    return "\n".join(["---", f"description: {_q(meta['description'])}", f"agent: {meta['agent']}", "---",
                      BANNER.format(src=src), "", body])


def claude_command(meta: dict, body: str, src: str) -> str:
    return "\n".join(["---", f"description: {meta['description']}", "---", BANNER.format(src=src), "",
                      body.replace("${input:session}", "$ARGUMENTS")])


def rendered() -> dict[Path, str]:
    out: dict[Path, str] = {}
    for src in sorted((ROOT / "agents" / "roles").glob("*.md")):
        meta, body = parse(src)
        rel = src.relative_to(ROOT).as_posix()
        out[ROOT / ".github" / "agents" / f"{meta['name']}.agent.md"] = copilot_agent(meta, body, rel)
        out[ROOT / ".claude" / "agents" / f"{meta['name']}.md"] = claude_agent(meta, body, rel)
    goal = ROOT / "prompts" / "tune-goal.md"
    if goal.exists():
        text = goal.read_text()
        m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
        meta = dict(re.findall(r"^(\w+):\s*(.*)$", m.group(1), re.M))
        body = m.group(2).strip() + "\n"
        out[ROOT / ".github" / "prompts" / "hetero-tune.prompt.md"] = copilot_prompt(meta, body, "prompts/tune-goal.md")
        out[ROOT / ".claude" / "commands" / "hetero-tune.md"] = claude_command(meta, body, "prompts/tune-goal.md")
    return out


def stale() -> list[str]:
    return [p.relative_to(ROOT).as_posix() for p, text in rendered().items()
            if not p.exists() or p.read_text() != text]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        bad = stale()
        for p in bad:
            print(f"stale: {p}", file=sys.stderr)
        return 1 if bad else 0
    for p, text in rendered().items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
