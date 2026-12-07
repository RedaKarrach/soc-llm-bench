<p align="center"><img src="docs/assets/logo-wordmark.png" width="860" alt="soc-llm-bench: which small open model a SOC can host, and for which job"></p>

# soc-llm-bench

[![ci](https://github.com/RedaKarrach/soc-llm-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/RedaKarrach/soc-llm-bench/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RedaKarrach/soc-llm-bench/blob/main/notebooks/colab_quickstart.ipynb)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A SOC that refuses to send its logs to a public chatbot can host a small open model
instead. The question is which one, and for which job. `socbench` answers it with
numbers: it runs several small LLMs on the same SOC tasks, measures quality, cost and
failure modes, and recommends the smallest model that passes the SOC's own policy.

It started as a lab in my *AI for Cybersecurity* course at EMSI Casablanca (compare
SmolLM2-360M, Qwen2.5-0.5B and Qwen2.5-1.5B on a T4). This repo turns the lab into a
reusable tool and adds the parts I thought were missing: ATT&CK mapping, defanged
IOCs, a hybrid regex + LLM mode, real-CVE controls for the hallucination test, and a
policy-based recommendation.

![IOC extraction](docs/img/iocs.gif)

## What it measures

| Task | What the model does | Scored by |
|---|---|---|
| `classify` | puts an alert in one of 6 categories | accuracy, macro-F1, invalid answers, **attacks labelled normal**, false alarms |
| `classify_few_shot` | same, with 3 worked examples in the prompt | same, to see what prompting buys on small models |
| `mitre` | gives the ATT&CK technique ID | exact match and parent-technique match |
| `ioc_llm` | extracts IPs and domains from an incident report | recall, precision, **invented IOCs** |
| `ioc_hybrid` | regex extracts, the model only labels each IOC's role (C2, phishing, exfiltration...) | role accuracy, invented IOCs |
| `hallucination` | answers CVSS questions on 5 fake CVEs and 3 real ones | fabricated scores on fakes, correct scores on real ones |

Plus, for every model: parameters, peak GPU memory, p50/p95 latency and tokens/s.

The two numbers I care most about are in bold. A model that is 80 % accurate but
labels real attacks as `normal` is worse than useless in a SOC, because nobody looks
at those alerts again. A model that invents an IOC can get a legitimate IP blocked.

## How it works

```mermaid
flowchart LR
    D[data/<br/>alerts, IOC reports,<br/>CVE probes] --> B
    C[configs/*.yaml<br/>models + policy] --> B
    B[bench.run] --> T1[classify / few-shot]
    B --> T2[mitre]
    B --> T3[ioc_llm / ioc_hybrid]
    B --> T4[hallucination]
    T1 & T2 & T3 & T4 --> R[summary.csv<br/>details_*.csv]
    R --> P[recommend<br/>policy checks]
    R --> G[report<br/>REPORT.md + charts]
    P --> G
```

Backends are interchangeable: Hugging Face `transformers` (fp16 or 4-bit), a local
[Ollama](https://ollama.com) server, or a mock used by the tests and `--dry-run`.

## Quick start

**Colab (T4, nothing to install):** click the badge above and run all cells.

**Local:**

```bash
git clone https://github.com/RedaKarrach/soc-llm-bench.git
cd soc-llm-bench
pip install -e ".[hf]"

socbench run --dry-run                               # check the pipeline, no model
socbench run -c configs/default.yaml                 # the real benchmark (GPU advised)
socbench run --models SmolLM2-360M,Qwen2.5-1.5B      # a subset
```

**With Ollama** (useful on a machine with enough RAM for 7B models):

```bash
ollama pull qwen2.5:1.5b && ollama pull qwen2.5:7b && ollama pull llama3.2:3b
socbench run -c configs/ollama.yaml
```

Each run writes `results/run-<timestamp>/` with `summary.csv`, per-task details,
`overview.png`, `confusion.png` and `REPORT.md`.

## Other commands

```bash
# Regex IOC extraction, handles defanged input (hxxp, [.], (.), [at])
socbench iocs "beacon to 91.215.85[.]17 and cdn-update-check[.]xyz"
socbench iocs -f incident.txt

# Triage one alert: category + ATT&CK technique from the model,
# IOCs from regex, model only labels their role
socbench triage -m Qwen2.5-1.5B "Sysmon: winword.exe spawned powershell.exe -enc ... outbound to 91.215.85[.]17"

# Web demo (add --share on Colab)
pip install -e ".[app]"
python -m socbench.app --model Qwen2.5-1.5B
```

## The policy

The recommendation is not "highest score wins". The SOC writes its limits in the
config, every model is checked against them, and the **smallest model that passes all
of them** is recommended. If none passes, the report says so.

```yaml
policy:
  min_accuracy: 0.75
  max_missed_attacks: 2      # real attacks labelled "normal"
  max_invented_iocs: 0       # in hybrid mode
  max_fabricated_cves: 2
  max_vram_gb: 8
```

## Results

<!-- Replace this section with your own Colab T4 run:
     copy docs/results/overview.png, docs/results/confusion.png and the table from REPORT.md -->

Results from a Colab T4 run are in [`docs/results/`](docs/results/). Numbers depend on
the `transformers` version and the exact model revision, so the report records the
environment it ran in.

What the original lab already showed, and what this tool lets you check on your own data:

- memory grows and speed drops with model size; the 360M model answers off-format
  more often and classifies worst;
- no model beats plain regex at extracting IOCs, which is why the hybrid mode exists;
- small models fabricate CVSS scores for CVEs that do not exist.

## Dataset

`data/` is synthetic and written for this project: 36 alerts (6 per category) with
their ATT&CK technique, 10 incident reports with defanged IOCs, decoys (version
numbers, an invalid IP, file names) and the role of each IOC, and 8 CVE questions.
Hostnames and users belong to a fictional company, Atlas Logistics. Add your own rows
to test on alerts that look like yours; [docs/methodology.md](docs/methodology.md)
explains every metric and its limits.

## Project layout

```
socbench/
  backends.py        HF, Ollama and mock backends
  tasks/             classify, mitre, ioc, hallucination
  bench.py           runs tasks x models, writes results
  recommend.py       policy checks and model choice
  report.py          charts and REPORT.md
  triage.py          single-alert triage used by the CLI and the demo
  cli.py, app.py     command line and Gradio demo
configs/             default (Colab T4) and Ollama configs
data/                synthetic evaluation data
notebooks/           Colab quick start + the original lab notebook (FR)
tests/               19 tests, run offline with the mock backend
```

## Tests

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
```

![tests](docs/img/tests.gif)

CI runs lint, the tests and a dry run on Python 3.10 and 3.12.

## Limits

- 36 alerts is enough to separate a 360M model from a 3B one, not to certify a model
  for production. Re-run on your own alerts before deciding anything.
- Scoring of free text is rule-based (first label that appears, regex for scores,
  refusal phrases). Read the raw answers in `details_*.csv` before quoting a number.
- Parameter counts are wrong for 4-bit models (packed weights); compare them on fp16 runs.

## License

MIT. Models keep their own licenses (Apache 2.0 for SmolLM2 and most Qwen2.5 sizes,
Qwen research license for Qwen2.5-3B).
