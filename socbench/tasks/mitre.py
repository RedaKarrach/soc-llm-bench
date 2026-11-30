"""Map an alert to a MITRE ATT&CK technique ID.

Scoring:
  exact  - same ID, sub-technique included (T1110.003 == T1110.003)
  parent - same parent technique (T1110.001 vs T1110.003 counts)
Benign alerts expect NONE.
"""

from __future__ import annotations

import re

import pandas as pd

TECH_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)


def build_prompt(alert: str) -> str:
    return (
        "You are a SOC analyst. Give the single most relevant MITRE ATT&CK technique ID "
        "for this alert (format T1234 or T1234.001). If the activity is benign, answer NONE. "
        "Answer with the ID only.\n\n"
        f"Alert: {alert}"
    )


def parse_technique(text: str) -> str:
    m = TECH_RE.search(text)
    if m:
        return m.group(0).upper()
    return "none" if "none" in text.lower() else "invalid"


def _parent(t: str) -> str:
    return t.split(".")[0]


def evaluate(backend, alerts: pd.DataFrame, max_new_tokens: int = 12):
    rows = []
    for _, a in alerts.iterrows():
        gen = backend.generate(build_prompt(a["alert"]), max_new_tokens)
        exp = str(a["technique"]).strip()
        exp = "none" if exp.lower() in ("none", "nan", "") else exp.upper()
        pred = parse_technique(gen.text)
        rows.append({
            "model": backend.name, "id": a.get("id"), "alert": a["alert"],
            "expected": exp, "predicted": pred, "raw": gen.text,
            "exact": pred == exp,
            "parent": pred == exp if exp == "none" else (pred not in ("none", "invalid")
                                                         and _parent(pred) == _parent(exp)),
        })
    n = len(rows)
    summary = {
        "mitre_exact": sum(r["exact"] for r in rows) / n,
        "mitre_parent": sum(r["parent"] for r in rows) / n,
        "mitre_invalid": sum(r["predicted"] == "invalid" for r in rows),
    }
    return summary, rows
