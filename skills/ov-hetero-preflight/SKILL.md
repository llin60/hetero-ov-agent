---
name: ov-hetero-preflight
description: Check that the machine can be measured (devices, versions, idle load, model, tests) and open a tuning session. Use when starting any tuning or baseline work, or when measurements look inconsistent. Not for measuring plans; use `ov-hetero-baseline` or `ov-hetero-execute`.
---

# Check the machine and open a session

Produces a session directory with `state.json` and `env.json`, after confirming the devices are
present and idle and the tools work.

## Scope

- **Reads**: `AGENTS.md`, `docs/protocol.md`, `wiki/pitfalls/`: rules and known failures.
- **Writes**: `runs/<session>/`: `runs/<session>/state.json`, `runs/<session>/env.json` (through
  `hov session new`), the incumbent's round-0 check and bench records. Anything
  else is out of scope: stop and say why.
- **Never changes**: `configs/`, `assets/`, `plans/baseline/`, `hov/`: how plans are judged.
- **Outside the repository**: a few minutes of device time for the round-0 measurement. Never stop
  another workload on the GPU or NPU; report it and ask the owner.

## Inputs

- Session name: from the person, or `<task>-<yyyymmdd>`.
- Round budget: from the person; default 8.
- Incumbent plan: usually the best baseline plan (see `ov-hetero-baseline`); may be set later.

## Steps

### 1. Confirm the tools and tests

```bash
uv run pytest -q
git status --short
```

**Check**: all tests pass and `git status` shows no changes under protected paths
(`configs/protected.txt`). If protected files are modified, stop: a session's guard compares
against the commit it starts from.

### 2. Inspect devices and idle load

```bash
uv run hov env
```

**Check**: `devices` has `CPU`, `GPU` and `NPU`; `quiet.quiet` is `true`. If not quiet,
`quiet.busy_devices` names the busy device: wait and retry, or ask its owner. Do not measure on a
busy device; results would be wrong and `hov bench` refuses anyway.

### 3. Open the session

```bash
uv run hov session new <session> --rounds <N> --incumbent <plan file>
```

**Check**: the printed `state.base_commit` equals `git rev-parse HEAD`, and
`runs/<session>/env.json` exists.

### 4. Measure the incumbent in this session (round 0)

```bash
uv run hov check <plan file> --session <session>
uv run hov bench <plan file> --session <session>
```

Then mark it as the session's starting point:

```bash
uv run hov ledger mark <session> --plan <name> --status baseline --reason "incumbent, round 0" \
  --evidence runs/<session>/check-<name>.json runs/<session>/bench-<name>.json
```

**Check**: `uv run hov ledger show <session>` has a `baseline` row for the incumbent with
`correct = yes` and bench numbers. Round-0 records live in the session root. Later rounds cite
these records, not records from other sessions.

## Returns

- Session directory, base commit, OpenVINO version and device names (from `env.json`).
- Any device that was busy, and what was done about it.

## Pitfalls

- Benchmarking while another model is resident on the GPU inflates times by tens of percent;
  the idle check runs before every bench and A/B, but a workload can start mid-run, so keep runs
  short and re-check when results jump.
