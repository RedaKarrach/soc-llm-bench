"""Single-alert triage: the way the benchmarked model would be used in the SOC.

The output is a JSON verdict. IOCs always come from regex; the model only
suggests a category, a technique and the role of each IOC. Every verdict is
flagged `needs_review` because it is a suggestion for an analyst, not an action.
"""

from __future__ import annotations

from .tasks import classify, ioc, mitre


def triage(backend, alert: str) -> dict:
    cat = classify.parse_label(
        backend.generate(classify.build_prompt(alert, few_shot=True), 10).text)
    tech = mitre.parse_technique(backend.generate(mitre.build_prompt(alert), 12).text)
    found = sorted(ioc.extract(alert))
    roles = {}
    if found:
        roles, _ = ioc.parse_roles(
            backend.generate(ioc.roles_prompt(alert, found), 120).text, set(found))
    return {
        "category": cat,
        "attack_technique": tech,
        "iocs": [dict(ioc.describe(v), role=roles.get(v, "unknown")) for v in found],
        "model": backend.name,
        "needs_review": True,
    }
