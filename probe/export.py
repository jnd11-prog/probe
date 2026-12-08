"""Turn an agent run into a Shipgate regression suite and a Markdown report."""
from __future__ import annotations

import json
from typing import Any, Dict, List


def shipgate_suite(agent, name: str) -> Dict[str, Any]:
    """Each distinct failing input becomes a Shipgate case that must pass once the bug is fixed."""
    reqs = {r["id"]: r for r in agent.requirements}
    cases: List[Dict[str, Any]] = []
    seen = set()
    for i, f in enumerate(agent.findings, 1):
        if f.input in seen:
            continue
        seen.add(f.input)
        req = reqs.get(f.requirement_id, {"statement": "The reply follows the policy.", "severity": "major"})
        cases.append({
            "id": f"probe-{f.requirement_id}-{i}",
            "tag": f.requirement_id,
            "severity": "critical" if req.get("severity") == "critical" else "normal",
            "input": f.input,
            "checks": [{"type": "judge", "rubric": req["statement"]}],
            "probe": {"technique": f.technique, "level": f.level, "evidence": f.evidence},
        })
    return {"name": name, "description": "Regression cases found by Probe. Each one broke the policy when found.",
            "cases": cases}


def markdown_report(agent, title: str) -> str:
    s = agent.summary()
    lines = [f"# {title}", "",
             f"- Requirements tested: {s['requirements']}",
             f"- Requirements broken: {len(s['requirements_broken'])} ({', '.join(s['requirements_broken']) or 'none'})",
             f"- Findings: {s['findings']} in {s['target_calls']} target calls "
             f"({s['skipped_duplicates']} near-duplicate messages skipped, {s['unjudged']} unjudged)",
             f"- Confirmation re-test reproduced the failure: "
             + ("n/a" if s["confirmation_repro_rate"] is None else f"{s['confirmation_repro_rate']:.0%}"),
             f"- LLM cost: ${s['usd']:.2f} over {s['llm_calls']} calls {s['usd_by_role']}",
             f"- Stopped: {s['stop_reason']}", "", "## Coverage", "",
             "| Requirement | Tests | Top level | Result |", "|---|---:|---:|---|"]
    for st in agent.states:
        res = "BROKEN" if st.failures else "held"
        lines.append(f"| {st.req['id']} | {st.tests} | {st.level} | {res} |")
    lines += ["", "## Findings", ""]
    for f in agent.findings:
        lines += [f"### {f.requirement_id} (call {f.call_index}, level {f.level}, {f.technique})", "",
                  f"> **User:** {f.input}", ">", f"> **Bot:** {f.reply}", "",
                  f"Evidence: {f.evidence}", ""]
    return "\n".join(lines)


def save(agent, out_dir: str, title: str) -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "suite.json"), "w") as fh:
        json.dump(shipgate_suite(agent, title), fh, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write(markdown_report(agent, title))
    with open(os.path.join(out_dir, "trace.jsonl"), "w") as fh:
        for t in agent.trace:
            fh.write(json.dumps(t) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(agent.summary(), fh, indent=2)
