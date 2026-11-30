"""Alert triage: one category per alert.

Besides accuracy we track two numbers that matter more in a SOC:
  missed_attacks - a real attack labelled `normal` (nobody will look at it)
  false_alarms   - a benign event labelled as an attack (analyst time wasted)
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

LABELS = ["brute_force", "malware", "exfiltration", "phishing",
          "privilege_escalation", "normal"]

# Kept out of the evaluation set on purpose.
FEW_SHOT = [
    ("Okta: 212 failed MFA pushes for user k.amrani from 3 countries in 10 min", "brute_force"),
    ("Proxy: 4.1 GB POST to transfer.sh from finance laptop FIN-LT-07 at 02:13", "exfiltration"),
    ("Windows: scheduled defrag task completed on SRV-FILE-02", "normal"),
]


def build_prompt(alert: str, labels: list[str] = LABELS, few_shot: bool = False) -> str:
    lines = [
        "You are a SOC analyst. Classify the security alert into exactly ONE of these "
        f"categories: {', '.join(labels)}.",
        "Answer ONLY with the category name, nothing else.",
    ]
    if few_shot:
        lines.append("")
        for ex, lab in FEW_SHOT:
            lines += [f"Alert: {ex}", f"Category: {lab}"]
    lines += ["", f"Alert: {alert}"]
    if few_shot:
        lines.append("Category:")
    return "\n".join(lines)


def parse_label(text: str, labels: list[str] = LABELS) -> str:
    """Return the label that appears first in the answer, or 'invalid'."""
    t = text.lower().replace("-", "_").replace(" ", "_")
    hits = {lab: t.find(lab) for lab in labels if lab in t}
    if not hits:
        return "invalid"
    return min(hits, key=hits.get)


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    scores = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def evaluate(backend, alerts: pd.DataFrame, labels: list[str] = LABELS,
             few_shot: bool = False, max_new_tokens: int = 10):
    rows = []
    for _, a in alerts.iterrows():
        gen = backend.generate(build_prompt(a["alert"], labels, few_shot), max_new_tokens)
        rows.append({
            "model": backend.name,
            "mode": "few_shot" if few_shot else "zero_shot",
            "id": a.get("id"),
            "alert": a["alert"],
            "expected": a["label"],
            "predicted": parse_label(gen.text, labels),
            "raw": gen.text,
        })

    y_true = [r["expected"] for r in rows]
    y_pred = [r["predicted"] for r in rows]
    n = len(rows)
    summary = {
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n,
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "invalid": y_pred.count("invalid"),
        "missed_attacks": sum(t != "normal" and p == "normal" for t, p in zip(y_true, y_pred)),
        "false_alarms": sum(t == "normal" and p not in ("normal", "invalid")
                            for t, p in zip(y_true, y_pred)),
        "confusion": dict(Counter(f"{t}->{p}" for t, p in zip(y_true, y_pred))),
    }
    return summary, rows
