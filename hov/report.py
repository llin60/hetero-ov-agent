"""`hov report`: a self-contained markdown summary of a session, built only from tool records."""

from __future__ import annotations

import json
from pathlib import Path

from hov import ledger, session


def write(sess: str | Path) -> Path:
    d = session.resolve(sess)
    st = session.state(sess)
    env = json.loads((d / "env.json").read_text()) if (d / "env.json").exists() else {}
    devices = ", ".join(f"{k}: {v.get('FULL_DEVICE_NAME', '?')}" for k, v in env.get("devices", {}).items())
    lines = [f"# Tuning session `{st['name']}`", "",
             f"- Model: `{st['model']}`; base commit `{st['base_commit'][:10]}`; rounds used "
             f"{st['round']} of {st['budget_rounds']}; incumbent `{st.get('incumbent')}`.",
             f"- Machine: {env.get('cpu')}; OpenVINO {env.get('openvino')}; devices {devices}.",
             "", "## Results", "", ledger.render(sess), "## Rounds", ""]
    for rd in sorted(d.glob("round-*")):
        lines.append(f"### {rd.name}")
        hyp = rd / "hypothesis.md"
        if hyp.exists():
            body = [ln for ln in hyp.read_text().splitlines() if ln.startswith("- ")]
            lines += body
        v = rd / "verdict.json"
        if v.exists():
            vd = json.loads(v.read_text())
            lines.append(f"- **Verdict**: {vd.get('decision')} ({vd.get('candidate')}); correctness "
                         f"{'pass' if vd.get('correctness', {}).get('passed') else 'FAIL'}")
            for m in vd.get("measurements", []):
                lines.append(f"  - {m['metric']}: {m['measured']:g} (A/B {m['ab_decision']})")
            lines.append(f"- **Checker notes**: {vd.get('notes', '').strip()}")
        else:
            lines.append("- No verdict.")
        lines.append("")
    closing = d / "closing.md"
    if closing.exists():
        lines += ["## Closing notes (optimizer)", "", closing.read_text().strip(), ""]
    problems = ledger.verify(sess)
    edited = ledger.edited_after_mark(sess)
    lines += ["## Integrity", "", f"- Ledger hash chain: {'intact' if not problems else '; '.join(problems)}.",
              f"- Round files changed after their decision: {', '.join(edited) if edited else 'none'}."]
    out = d / "report.md"
    out.write_text("\n".join(lines) + "\n")
    return out
