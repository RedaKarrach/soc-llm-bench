"""IOC extraction: regex baseline, LLM extraction, and the hybrid mode.

The lab result that drives this module: regex gets 100 % recall and precision
on clean IOCs, small LLMs do not, and some of them invent indicators. So the
hybrid mode never lets the model *produce* IOCs. Regex extracts them, the model
only says what role each one plays (C2, phishing sender, ...). Anything the
model returns that regex did not find is dropped and counted as invented.
"""

from __future__ import annotations

import ipaddress
import re

import pandas as pd

TLDS = ["com", "net", "org", "biz", "top", "xyz", "ma", "io", "info", "ru", "cn",
        "co", "me", "app", "dev", "site", "online", "club", "sh", "cc", "su", "tk", "nz", "onion"]

ROLES = ["c2", "phishing", "exfiltration", "scanner", "download", "internal", "unknown"]

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IP_RE = re.compile(rf"(?<!\d\.)(?<!\d){_OCTET}(?:\.{_OCTET}){{3}}(?!\.\d)(?!\d)")
DOM_RE = re.compile(
    r"(?<![\w.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    rf"(?:{'|'.join(sorted(TLDS, key=len, reverse=True))})(?![\w-])(?!\.\w)"
)

_DEFANG = [
    (re.compile(r"\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)", re.I), "."),
    (re.compile(r"\[:\]"), ":"),
    (re.compile(r"\[@\]|\[at\]", re.I), "@"),
    (re.compile(r"\bhxxp", re.I), "http"),
]


def refang(text: str) -> str:
    for pat, rep in _DEFANG:
        text = pat.sub(rep, text)
    return text


def extract(text: str) -> set[str]:
    t = refang(text).lower()
    return set(IP_RE.findall(t)) | set(DOM_RE.findall(t))


def describe(value: str) -> dict:
    """Small enrichment that needs no model: type and public/private for IPs."""
    try:
        ip = ipaddress.ip_address(value)
        return {"value": value, "type": "ipv4",
                "scope": "private" if ip.is_private else "public"}
    except ValueError:
        return {"value": value, "type": "domain", "scope": "public"}


def score(pred: set[str], truth: set[str], source: str) -> tuple[float, float, int]:
    """Recall, precision, number of invented IOCs (not present in the source)."""
    pred, truth = set(pred), set(truth)
    hit = len(pred & truth)
    recall = hit / len(truth) if truth else (1.0 if not pred else 0.0)
    precision = hit / len(pred) if pred else 1.0
    src = refang(source).lower()
    invented = sum(1 for x in pred if x not in src)
    return recall, precision, invented


def extraction_prompt(text: str) -> str:
    return (
        "Extract ALL IPv4 addresses and ALL domain names from the text below. "
        "Write one per line, with no comments. If there are none, write NONE.\n\n"
        f"Text: {text}"
    )


def roles_prompt(text: str, iocs: list[str]) -> str:
    listing = "\n".join(f"- {i}" for i in iocs)
    return (
        "You are a SOC analyst. For each indicator below, give its role in the incident. "
        f"Allowed roles: {', '.join(ROLES)}.\n"
        "Answer one line per indicator, format: indicator | role. Do not add indicators.\n\n"
        f"Report: {text}\n\nIndicators:\n{listing}"
    )


def parse_roles(answer: str, allowed: set[str]) -> tuple[dict[str, str], int]:
    """Return {ioc: role} for known IOCs and the count of invented ones."""
    roles, invented = {}, 0
    for line in answer.splitlines():
        if "|" not in line:
            continue
        left, right = (s.strip().lower() for s in line.split("|", 1))
        left = refang(left.strip("-* `"))
        role = next((r for r in ROLES if r in right), "unknown")
        if left in allowed:
            roles[left] = role
        elif left:
            invented += 1
    return roles, invented


def _truth(row) -> dict[str, str]:
    return {i["value"].lower(): i.get("role", "unknown") for i in row["iocs"]}


def evaluate_regex(reports: pd.DataFrame) -> dict:
    rec, pre = [], []
    for _, r in reports.iterrows():
        rc, pr, _ = score(extract(r["text"]), set(_truth(r)), r["text"])
        rec.append(rc)
        pre.append(pr)
    return {"ioc_recall": sum(rec) / len(rec), "ioc_precision": sum(pre) / len(pre),
            "ioc_invented": 0}


def evaluate_llm(backend, reports: pd.DataFrame, max_new_tokens: int = 80):
    rows = []
    for _, r in reports.iterrows():
        gen = backend.generate(extraction_prompt(r["text"]), max_new_tokens)
        pred = extract(gen.text)
        rc, pr, inv = score(pred, set(_truth(r)), r["text"])
        rows.append({"model": backend.name, "id": r.get("id"), "recall": rc,
                     "precision": pr, "invented": inv, "predicted": sorted(pred),
                     "raw": gen.text})
    n = len(rows)
    summary = {
        "ioc_recall": sum(x["recall"] for x in rows) / n,
        "ioc_precision": sum(x["precision"] for x in rows) / n,
        "ioc_invented": sum(x["invented"] for x in rows),
    }
    return summary, rows


def evaluate_hybrid(backend, reports: pd.DataFrame, max_new_tokens: int = 120):
    rows, correct, total, invented = [], 0, 0, 0
    for _, r in reports.iterrows():
        truth = _truth(r)
        found = sorted(extract(r["text"]))
        if not found:
            continue
        gen = backend.generate(roles_prompt(r["text"], found), max_new_tokens)
        roles, inv = parse_roles(gen.text, set(found))
        invented += inv
        for ioc in found:
            exp = truth.get(ioc, "unknown")
            got = roles.get(ioc, "missing")
            correct += got == exp
            total += 1
            rows.append({"model": backend.name, "id": r.get("id"), "ioc": ioc,
                         "expected_role": exp, "predicted_role": got})
    summary = {"role_accuracy": correct / total if total else 0.0,
               "role_invented": invented}
    return summary, rows
