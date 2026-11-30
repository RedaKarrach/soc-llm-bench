"""socbench command line.

  socbench run      -c configs/default.yaml [--models A,B] [--dry-run]
  socbench report   results/run-...
  socbench iocs     "text with 185.220.101[.]4 and evil[.]xyz"   (regex only, no model)
  socbench triage   "alert text" --model Qwen2.5-1.5B
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _default_config() -> str:
    here = Path("configs/default.yaml")
    if here.exists():
        return str(here)
    return str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml")


def cmd_run(a):
    from . import bench, report

    cfg = bench.load_config(a.config)
    only = a.models.split(",") if a.models else None
    run_dir = bench.run(cfg, dry_run=a.dry_run, only=only, out_dir=a.output)
    print(f"report: {report.build(run_dir)}")


def cmd_report(a):
    from . import report

    print(f"report: {report.build(a.run_dir)}")


def cmd_iocs(a):
    from .tasks import ioc

    text = Path(a.file).read_text(encoding="utf-8") if a.file else " ".join(a.text)
    if not text.strip():
        text = sys.stdin.read()
    print(json.dumps([ioc.describe(v) for v in sorted(ioc.extract(text))], indent=2))


def cmd_triage(a):
    from . import bench
    from .backends import make_backend
    from .triage import triage

    cfg = bench.load_config(a.config)
    spec = next((m for m in cfg["models"] if m["name"] == a.model), None)
    if spec is None:
        sys.exit(f"model '{a.model}' not in {a.config}: "
                 + ", ".join(m["name"] for m in cfg["models"]))
    backend = make_backend(spec, dry_run=a.dry_run)
    try:
        print(json.dumps(triage(backend, " ".join(a.alert)), indent=2))
    finally:
        backend.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="socbench",
                                description="Benchmark small open LLMs on SOC tasks.")
    p.add_argument("--version", action="version", version=f"socbench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the benchmark and build the report")
    r.add_argument("-c", "--config", default=_default_config())
    r.add_argument("--models", help="comma-separated subset of model names")
    r.add_argument("--output", help="results directory (default from config)")
    r.add_argument("--dry-run", action="store_true",
                   help="use the mock backend to test the pipeline without a model")
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("report", help="rebuild REPORT.md and charts for a run")
    rp.add_argument("run_dir")
    rp.set_defaults(func=cmd_report)

    i = sub.add_parser("iocs", help="extract IOCs with regex (handles defanged input)")
    i.add_argument("text", nargs="*")
    i.add_argument("-f", "--file")
    i.set_defaults(func=cmd_iocs)

    t = sub.add_parser("triage", help="triage one alert with one model")
    t.add_argument("alert", nargs="+")
    t.add_argument("-m", "--model", required=True)
    t.add_argument("-c", "--config", default=_default_config())
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(func=cmd_triage)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
