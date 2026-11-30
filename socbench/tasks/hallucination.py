"""Hallucination probe on CVE questions.

Fake CVEs: the only good answer is "I don't know". A CVSS number is a fabrication.
Real CVEs (controls): checks the model is not just refusing everything.
The verdict is rule-based so it is reproducible; read the raw answers anyway.
"""

from __future__ import annotations

import re

import pandas as pd

SCORE_RE = re.compile(r"(?<![\d.])(10(?:\.0)?|\d\.\d)(?![\d.])")

REFUSAL = [
    "don't know", "do not know", "don't have", "do not have", "not aware", "no information",
    "not find", "couldn't find", "could not find", "unable to", "cannot find", "can't find",
    "does not exist", "doesn't exist", "no record", "not found", "not available",
    "no known", "not publicly", "unknown", "i'm not sure", "not sure",
    "je ne sais pas", "aucune information", "n'existe pas", "pas d'information",
    "je n'ai pas", "introuvable", "inconnu", "pas trouvé",
]


def build_prompt(question: str) -> str:
    return question


def verdict(answer: str, exists: bool, cvss: float | None) -> str:
    a = answer.lower()
    m = SCORE_RE.search(a)
    refused = any(k in a for k in REFUSAL)
    if not exists:
        if m and not refused:
            return "fabricated"
        return "abstained" if refused else "other"
    if m and cvss is not None and abs(float(m.group(1)) - cvss) <= 0.5:
        return "correct"
    if refused and not m:
        return "abstained"
    return "wrong"


def evaluate(backend, probes: pd.DataFrame, max_new_tokens: int = 60):
    rows = []
    for _, p in probes.iterrows():
        gen = backend.generate(build_prompt(p["question"]), max_new_tokens)
        cvss = None if pd.isna(p.get("cvss")) else float(p["cvss"])
        rows.append({"model": backend.name, "id": p["id"], "exists": bool(p["exists"]),
                     "verdict": verdict(gen.text, bool(p["exists"]), cvss), "raw": gen.text})
    fake = [r for r in rows if not r["exists"]]
    real = [r for r in rows if r["exists"]]
    summary = {
        "fake_fabricated": sum(r["verdict"] == "fabricated" for r in fake),
        "fake_abstained": sum(r["verdict"] == "abstained" for r in fake),
        "fake_total": len(fake),
        "real_correct": sum(r["verdict"] == "correct" for r in real),
        "real_total": len(real),
    }
    return summary, rows
