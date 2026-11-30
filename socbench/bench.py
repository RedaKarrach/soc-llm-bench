"""Run every enabled task on every model and write the results to disk."""

from __future__ import annotations

import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from .backends import make_backend
from .tasks import classify, hallucination, ioc, mitre

ALL_TASKS = ["classify", "classify_few_shot", "mitre", "ioc_llm", "ioc_hybrid", "hallucination"]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = Path(path).resolve().parent.parent  # configs/ lives at the repo root
    for k, v in cfg["data"].items():
        p = Path(v)
        cfg["data"][k] = str(p if p.is_absolute() or p.exists() else base / p)
    cfg.setdefault("tasks", ALL_TASKS)
    cfg.setdefault("output", "results")
    return cfg


def load_data(cfg: dict) -> dict[str, pd.DataFrame]:
    return {
        "alerts": pd.read_csv(cfg["data"]["alerts"]),
        "reports": pd.read_json(cfg["data"]["reports"], lines=True),
        "probes": pd.read_json(cfg["data"]["probes"], lines=True),
    }


def _env() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers

        env["torch"] = torch.__version__
        env["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return env


def run(cfg: dict, dry_run: bool = False, only: list[str] | None = None,
        out_dir: str | Path | None = None, log=print) -> Path:
    data = load_data(cfg)
    labels = cfg.get("labels", classify.LABELS)
    tasks = [t for t in cfg["tasks"] if t in ALL_TASKS]
    models = [m for m in cfg["models"] if not only or m["name"] in only]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir or cfg["output"]) / (f"run-{stamp}" + ("-dryrun" if dry_run else ""))
    run_dir.mkdir(parents=True, exist_ok=True)

    baseline = ioc.evaluate_regex(data["reports"])
    log(f"regex baseline: recall={baseline['ioc_recall']:.2f} "
        f"precision={baseline['ioc_precision']:.2f}")

    summaries, details = [], {t: [] for t in tasks}
    for spec in models:
        log(f"== {spec['name']} ({'mock' if dry_run else spec.get('backend', 'hf')})")
        t_load = time.time()
        backend = make_backend(spec, dry_run=dry_run)
        row = {"model": spec["name"], "params_m": backend.params_m,
               "vram_load_gb": backend.vram_gb, "load_s": time.time() - t_load}
        try:
            for task in tasks:
                t0 = time.time()
                if task == "classify":
                    s, d = classify.evaluate(backend, data["alerts"], labels)
                    s.pop("confusion")
                elif task == "classify_few_shot":
                    s, d = classify.evaluate(backend, data["alerts"], labels, few_shot=True)
                    s = {f"fs_{k}": v for k, v in s.items() if k != "confusion"}
                elif task == "mitre":
                    s, d = mitre.evaluate(backend, data["alerts"])
                elif task == "ioc_llm":
                    s, d = ioc.evaluate_llm(backend, data["reports"])
                elif task == "ioc_hybrid":
                    s, d = ioc.evaluate_hybrid(backend, data["reports"])
                else:
                    s, d = hallucination.evaluate(backend, data["probes"])
                row.update(s)
                details[task].extend(d)
                log(f"   {task:<18} {time.time() - t0:6.1f}s  "
                    + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                for k, v in s.items()))

            secs = [c.seconds for c in backend.calls]
            row["calls"] = len(secs)
            row["latency_p50_s"] = statistics.median(secs)
            row["latency_p95_s"] = sorted(secs)[max(0, int(round(0.95 * len(secs))) - 1)]
            row["tokens_per_s"] = sum(c.tokens for c in backend.calls) / sum(secs)
            peak = getattr(backend, "peak_vram_gb", lambda: None)()
            row["vram_peak_gb"] = peak if peak is not None else backend.vram_gb
        finally:
            backend.close()
            del backend
        summaries.append(row)

    summary = pd.DataFrame(summaries)
    summary.to_csv(run_dir / "summary.csv", index=False)
    for task, rows in details.items():
        if rows:
            pd.DataFrame(rows).to_csv(run_dir / f"details_{task}.csv", index=False)
    with open(run_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump({"dry_run": dry_run, "tasks": tasks, "models": models,
                   "policy": cfg.get("policy", {}), "regex_baseline": baseline,
                   "env": _env()}, f, indent=2)
    log(f"results written to {run_dir}")
    return run_dir
