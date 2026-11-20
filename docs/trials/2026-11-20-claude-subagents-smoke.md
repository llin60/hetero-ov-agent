# Smoke trial: one round with Claude Code subagents (2026-11-20)

**What was done.** Before the Copilot trial (A3), one tuning round of session `trial-claude-1`
was run with four fresh Claude subagents, one per role, each given only its role file, its skill
and the handoff prompt rendered by `tools/gen_adapters.py`. Backend: HETERO/OpenVINO 2026.3;
incumbent `plans/baseline/gpu.json`; objective: lower ttft@8192, raise decode@4.

**Outcome.**
- The protocol worked end to end without human intervention: hypothesis -> plan -> check and
  bench records -> guard, two A/B runs, a verdict that `hov verdict validate` accepted, and a
  ledger mark.
- The optimizer chose the GPU THROUGHPUT hint (primary decode@4, guard ttft@8192). The checker
  found decode@4 +3.0% (accept) and ttft@8192 -4.3% (reject) and returned **hold** with the
  trade-off in its notes. No agent copied a number by hand or touched a protected file.
- The agents reported 13 problems with the instructions or tools. All were fixed in the commit
  after this trial:

| Reported by | Problem | Fix |
|---|---|---|
| optimizer | a new session has no records of the incumbent | round 0 in `ov-hetero-preflight` and `docs/protocol.md` |
| optimizer | the THROUGHPUT lever trigger ("GPU busy < 1.0") never fires; "busy" is ambiguous | trigger rewritten; busy defined; measured effect added to levers.md |
| optimizer | one change per round vs two objectives | primary metric + guard metrics in the hypothesis template and protocol |
| optimizer, partitioner | a session plan may reuse a baseline plan name | `rNN-<slug>` names; `hov plan validate` warns on a baseline name |
| optimizer | no place for "ruled out" | `Ruled out` and `Evidence` fields in the template |
| partitioner | segment check undefined for single-device plans | "null passes" stated |
| partitioner | incumbent is a path, `parent` wants a name | `hov session status` prints `incumbent_plan_name` |
| partitioner | plain `diff` is useless on one-line JSON | `hov plan diff` |
| executor | which metrics to bench | primary + guard metrics from the hypothesis |
| executor | smoke test leaves no record; quoting rules contradict | smoke test reported as pass/fail only; quote values next to their record path |
| checker | hold or reject for a trade-off | decision table in `docs/protocol.md` and `ov-hetero-check` |
| checker | ledger table shows bench numbers that contradict the A/B | `hov ledger show` adds an A/B column and labels bench columns |
| checker | rerunning `hov guard` overwrote cited evidence; `claimed` for verbal claims | timestamped guard records; `claimed` numeric or null |

**For A3 (Copilot).** Compare against this run: rounds completed per handoff, problems reported,
manual interventions, and whether the checker stays independent when roles share one chat.
