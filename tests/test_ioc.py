import pandas as pd

from socbench.tasks import ioc


def test_refang():
    assert ioc.refang("hxxps://evil[.]com/a") == "https://evil.com/a"
    assert ioc.refang("1(.)2[.]3{.}4") == "1.2.3.4"


def test_extract_defanged_and_emails():
    text = "C2 91.215.85[.]17, mail from hr@payroll-update[.]xyz, link hxxp://a.b-c[.]top/x"
    assert ioc.extract(text) == {"91.215.85.17", "payroll-update.xyz", "a.b-c.top"}


def test_extract_rejects_decoys():
    text = "build 10.0.19045, agent 4.7.2, bad ip 312.45.1.9, file invoice.pdf.exe, v1.2.3.4.5"
    assert ioc.extract(text) == set()


def test_ip_at_sentence_end():
    assert ioc.extract("Seen from 45.155.205.233.") == {"45.155.205.233"}


def test_describe_scope():
    assert ioc.describe("10.20.1.15")["scope"] == "private"
    assert ioc.describe("8.8.8.8")["scope"] == "public"
    assert ioc.describe("evil.xyz")["type"] == "domain"


def test_score():
    src = "beacon to 1.2.3.4 and evil.xyz"
    assert ioc.score({"1.2.3.4"}, {"1.2.3.4", "evil.xyz"}, src) == (0.5, 1.0, 0)
    r, p, inv = ioc.score({"1.2.3.4", "made.up.com"}, {"1.2.3.4"}, src)
    assert (r, p, inv) == (1.0, 0.5, 1)
    assert ioc.score(set(), set(), "nothing") == (1.0, 1.0, 0)
    assert ioc.score({"x.com"}, set(), "nothing")[0] == 0.0


def test_parse_roles_drops_invented():
    roles, invented = ioc.parse_roles(
        "1.2.3.4 | c2\nevil[.]xyz | Phishing domain\nfake.com | c2\nnoise", {"1.2.3.4", "evil.xyz"})
    assert roles == {"1.2.3.4": "c2", "evil.xyz": "phishing"}
    assert invented == 1


def test_dataset_regex_baseline_is_perfect():
    reports = pd.read_json("data/ioc_reports.jsonl", lines=True)
    b = ioc.evaluate_regex(reports)
    assert b["ioc_recall"] == 1.0 and b["ioc_precision"] == 1.0
