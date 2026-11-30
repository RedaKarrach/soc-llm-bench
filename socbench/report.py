"""Charts and a Markdown report from a run directory."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import recommend  # noqa: E402
from .tasks.classify import LABELS  # noqa: E402

# Fixed categorical order: a model keeps its colour across every chart.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

PANELS = [
    ("accuracy", "Alert classification accuracy", (0, 1)),
    ("missed_attacks", "Attacks labelled 'normal' (lower is better)", None),
    ("mitre_parent", "ATT&CK technique (parent match)", (0, 1)),
    ("ioc_recall", "IOC recall, LLM extraction", (0, 1)),
    ("tokens_per_s", "Generation speed (tokens/s)", None),
    ("vram_peak_gb", "Peak GPU memory (GB)", None),
]


def _style(ax, title):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def overview_chart(summary: pd.DataFrame, baseline: dict, path: Path) -> None:
    colors = {m: SERIES[i % len(SERIES)] for i, m in enumerate(summary["model"])}
    panels = [p for p in PANELS if p[0] in summary and summary[p[0]].fillna(0).gt(0).any()]
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.6 * rows), squeeze=False)
    for ax, (col, title, ylim) in zip(axes.flat, panels):
        vals = summary[col].fillna(0)
        bars = ax.bar(summary["model"], vals, width=0.6,
                      color=[colors[m] for m in summary["model"]], edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}" if isinstance(v, float) and v < 100 else f"{v:.0f}",
                        (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8, color=TEXT,
                        xytext=(0, 2), textcoords="offset points")
        if col == "ioc_recall":
            ax.axhline(baseline["ioc_recall"], color=TEXT, linestyle="--", linewidth=1)
            ax.annotate("regex", (len(vals) - 0.5, baseline["ioc_recall"]), fontsize=8,
                        color=TEXT, ha="right", va="bottom")
        if ylim:
            ax.set_ylim(*ylim[0:1], max(ylim[1], vals.max()) * 1.12)
        ax.tick_params(axis="x", rotation=10)
        _style(ax, title)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def confusion_chart(details: pd.DataFrame, path: Path) -> None:
    models = list(dict.fromkeys(details["model"]))
    preds = LABELS + ["invalid"]
    cols = min(len(models), 2)
    rows = (len(models) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 4.6 * rows), squeeze=False)
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    for ax, m in zip(axes.flat, models):
        d = details[details["model"] == m]
        mat = pd.crosstab(d["expected"], d["predicted"]).reindex(
            index=LABELS, columns=preds, fill_value=0)
        vmax = max(1, mat.values.max())
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", BLUES)
        ax.imshow(mat.values, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.values[i, j]
                if v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=8,
                            color="white" if v > vmax * 0.55 else TEXT)
        ax.set_xticks(range(len(preds)), [p.replace("_", "\n") for p in preds], fontsize=7)
        ax.set_yticks(range(len(LABELS)), LABELS, fontsize=7)
        ax.set_xlabel("predicted", fontsize=8, color=MUTED)
        ax.set_title(m, fontsize=10, color=TEXT, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(_fmt(v) for v in r) + " |"
                            for r in df.itertuples(index=False))


def build(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(run_dir / "summary.csv")
    overview_chart(summary, meta["regex_baseline"], run_dir / "overview.png")

    cls_path = run_dir / "details_classify.csv"
    cls = pd.read_csv(cls_path) if cls_path.exists() else None
    if cls is not None:
        confusion_chart(cls, run_dir / "confusion.png")

    rec = recommend.evaluate(summary, meta.get("policy", {}))
    out = ["# SOC LLM benchmark report", ""]
    if meta["dry_run"]:
        out += ["> **Dry run with the mock backend.** These numbers test the pipeline, "
                "not a model. Do not publish them.", ""]
    env = meta.get("env", {})
    out += [f"Environment: {', '.join(f'{k} {v}' for k, v in env.items())}", ""]

    cols = [c for c in ["model", "params_m", "vram_peak_gb", "accuracy", "fs_accuracy",
                        "macro_f1", "invalid", "missed_attacks", "false_alarms", "mitre_parent",
                        "ioc_recall", "ioc_precision", "ioc_invented", "role_accuracy",
                        "role_invented", "fake_fabricated", "real_correct", "latency_p50_s",
                        "tokens_per_s"] if c in summary]
    b = meta["regex_baseline"]
    out += ["## Results", "", _table(summary[cols]), "",
            f"Regex baseline for IOC extraction: recall {b['ioc_recall']:.2f}, "
            f"precision {b['ioc_precision']:.2f}.", "",
            "![overview](overview.png)", ""]
    if cls is not None:
        out += ["![confusion](confusion.png)", ""]

    out += ["## Recommendation", "",
            f"**{rec['model']}**: {rec['reason']}.", "",
            "| model | check | value | limit | ok |", "|---|---|---|---|---|"]
    for r in rec["per_model"]:
        for c in r["checks"]:
            out.append(f"| {r['model']} | {c['check']} | {c['value']:.2f} | {c['limit']} | "
                       f"{'yes' if c['ok'] else 'NO'} |")
    out.append("")

    if cls is not None:
        err = cls[cls["expected"] != cls["predicted"]]
        top = (err.groupby(["model", "expected", "predicted"]).size()
               .reset_index(name="count").sort_values("count", ascending=False).head(10))
        out += ["## Most frequent classification errors", "", _table(top), ""]

    hal_path = run_dir / "details_hallucination.csv"
    if hal_path.exists():
        hal = pd.read_csv(hal_path)
        fake = hal[~hal["exists"]][["model", "id", "verdict", "raw"]].copy()
        fake["raw"] = fake["raw"].astype(str).str.replace("\n", " ").str.slice(0, 140)
        out += ["## Answers to fake CVEs", "", _table(fake), ""]

    path = run_dir / "REPORT.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path
