"""Pick the smallest model that passes the SOC policy.

The policy is a set of hard limits from the config. A model either passes all
of them or it is out. Among the ones that pass, the smallest wins: it is
cheaper to host and faster to answer, and bigger only matters if it changes a
decision.
"""

from __future__ import annotations

import pandas as pd

CHECKS = [
    # (policy key, summary column, comparison, label)
    ("min_accuracy", "accuracy", ">=", "classification accuracy"),
    ("max_missed_attacks", "missed_attacks", "<=", "attacks labelled normal"),
    ("max_invented_iocs", "role_invented", "<=", "IOCs invented in hybrid mode"),
    ("max_fabricated_cves", "fake_fabricated", "<=", "fake CVEs given a score"),
    ("max_vram_gb", "vram_peak_gb", "<=", "peak VRAM (GB)"),
    ("min_tokens_per_s", "tokens_per_s", ">=", "generation speed (tok/s)"),
]


def evaluate(summary: pd.DataFrame, policy: dict) -> dict:
    results = []
    for _, row in summary.iterrows():
        checks = []
        for key, col, op, label in CHECKS:
            if key not in policy or col not in row or pd.isna(row[col]):
                continue
            limit, value = policy[key], float(row[col])
            ok = value >= limit if op == ">=" else value <= limit
            checks.append({"check": label, "value": value, "limit": f"{op} {limit}", "ok": ok})
        results.append({"model": row["model"], "params_m": row.get("params_m"),
                        "passed": all(c["ok"] for c in checks), "checks": checks})

    passed = [r for r in results if r["passed"]]
    if passed:
        best = min(passed, key=lambda r: r["params_m"] or 0)
        reason = "smallest model that passes every policy check"
    else:
        best_row = summary.sort_values(["accuracy", "missed_attacks"],
                                       ascending=[False, True]).iloc[0]
        best = next(r for r in results if r["model"] == best_row["model"])
        reason = "no model passes the policy; highest accuracy shown, NOT cleared for deployment"
    return {"model": best["model"], "reason": reason, "cleared": bool(passed),
            "per_model": results}
