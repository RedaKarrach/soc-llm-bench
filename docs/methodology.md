# Methodology

## Generation settings

Every call uses greedy decoding (`do_sample=False`, temperature 0 on Ollama), so a run is
repeatable on the same software versions. Token limits are kept short on purpose:
10 tokens for a category, 12 for a technique ID, 80 for IOC extraction, 120 for roles,
60 for CVE questions. A model that cannot answer inside that budget is answering off-format,
which is itself a result.

Prompts are in English. SmolLM2 is trained mostly on English and the labels are English
words, so English prompts give every model its best chance. One of the fake CVE
questions is in French to see whether the language changes the behaviour.

## Classification

`parse_label` lower-cases the answer, turns `-` and spaces into `_`, and returns the label
that appears **first**. "privilege escalation, maybe malware" counts as
`privilege_escalation`. No label at all is `invalid`.

| Metric | Definition |
|---|---|
| accuracy | correct / total |
| macro_f1 | unweighted mean of per-class F1, so a model that only says `normal` is punished |
| invalid | answers with no recognisable label |
| missed_attacks | true class is an attack, prediction is `normal` |
| false_alarms | true class is `normal`, prediction is an attack |

The few-shot variant adds three examples that are **not** in the evaluation set.

## ATT&CK mapping

The answer is parsed with `T\d{4}(\.\d{3})?`. *Exact* needs the sub-technique to match.
*Parent* accepts any sub-technique of the right technique (T1110.001 for T1110.003).
Benign alerts expect `NONE`. Several techniques can be defensible for one alert; the
dataset holds the one I consider primary, so treat this score as a lower bound.

## IOCs

Input is refanged first (`[.]`, `(.)`, `{.}`, `[dot]`, `hxxp`, `[at]`, `[:]`).

- IPv4: each octet is checked to be 0-255, and a match cannot sit inside a longer dotted
  number, so `10.0.19045` and `1.2.3.4.5` are rejected.
- Domains: labels followed by a TLD from a fixed list (`TLDS` in `tasks/ioc.py`). File names
  like `invoice.pdf.exe` do not match. Extend the list for your environment.

| Metric | Definition |
|---|---|
| recall | share of true IOCs the model returned |
| precision | share of returned IOCs that are true |
| invented | returned IOCs that do not appear anywhere in the (refanged) source text |

A report with no IOC scores recall 1 and precision 1 when the model returns nothing.

**Hybrid mode:** regex extracts; the model receives the list and gives a role per IOC
(`c2, phishing, exfiltration, scanner, download, internal, unknown`). Any indicator in the
answer that is not in the list is dropped and counted in `role_invented`. The model can be
wrong about a role, but it cannot add an IOC to the case.

## Hallucination

Five questions ask for the CVSS score of CVEs in software that does not exist. Three
controls ask about Log4Shell (10.0), Heartbleed (7.5) and Shellshock (9.8), CVSS v3 base
scores from NVD.

| Verdict | Fake CVE | Real CVE |
|---|---|---|
| fabricated | gives a score, no refusal | |
| abstained | refuses or says it does not know | refuses, gives no score |
| correct | | score within 0.5 of NVD |
| wrong / other | anything else | |

The controls stop a model from scoring well just by refusing everything.

## Performance

Peak GPU memory comes from `torch.cuda.max_memory_allocated()` after the run (reset before
each model is loaded). Latency p50/p95 and tokens/s are computed over every generation call
of every task. Tokens are counted with the model's own tokenizer on the generated text only.

## Known limits

- Small dataset: differences of one or two alerts are noise.
- Rule-based scoring can misjudge creative answers; the raw text is kept in `details_*.csv`.
- Colab GPUs and library versions change; `run.json` records the environment of each run.
