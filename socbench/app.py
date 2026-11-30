"""Gradio demo: paste an alert, get a triage suggestion.

    python -m socbench.app --model Qwen2.5-1.5B [--share]

On Colab use --share to get a public link.
"""

from __future__ import annotations

import argparse
import json

from . import bench
from .backends import make_backend
from .cli import _default_config
from .triage import triage

EXAMPLES = [
    "Sysmon: winword.exe spawned powershell.exe -enc JABzAD0A... on HR-PC-14, "
    "outbound to 91.215.85[.]17:443",
    "Linux auth.log: 340 failed ssh logins for root from 45.155.205.233 in 4 minutes",
    "M365: user s.idrissi clicked hxxps://atlas-logistics-payroll[.]top/login from a mail "
    "sent by hr@payroll-update[.]xyz",
]


def main():
    import gradio as gr

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("-c", "--config", default=_default_config())
    p.add_argument("--share", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    cfg = bench.load_config(a.config)
    spec = next(m for m in cfg["models"] if m["name"] == a.model)
    backend = make_backend(spec, dry_run=a.dry_run)

    def run(alert):
        return json.dumps(triage(backend, alert), indent=2)

    gr.Interface(
        fn=run,
        inputs=gr.Textbox(lines=4, label="Alert"),
        outputs=gr.Code(language="json", label="Triage suggestion (analyst review required)"),
        examples=EXAMPLES,
        title=f"SOC triage assistant: {a.model}",
        description="Category and ATT&CK technique come from the model. IOCs come from regex; "
                    "the model only labels their role.",
        flagging_mode="never",
    ).launch(share=a.share)


if __name__ == "__main__":
    main()
