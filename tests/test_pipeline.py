import json

import pandas as pd

from socbench import bench, recommend, report
from socbench.backends import MockBackend
from socbench.cli import main
from socbench.triage import triage


def test_dry_run_end_to_end(tmp_path):
    cfg = bench.load_config("configs/default.yaml")
    run_dir = bench.run(cfg, dry_run=True, out_dir=tmp_path, log=lambda *_: None)
    summary = pd.read_csv(run_dir / "summary.csv")
    assert len(summary) == len(cfg["models"])
    for col in ["accuracy", "fs_accuracy", "mitre_parent", "ioc_recall", "role_accuracy",
                "fake_fabricated", "tokens_per_s", "latency_p95_s"]:
        assert col in summary
    md = report.build(run_dir).read_text()
    assert "Dry run" in md and (run_dir / "overview.png").exists()
    assert (run_dir / "confusion.png").exists()


def test_recommend_picks_smallest_passing():
    s = pd.DataFrame([
        {"model": "big", "params_m": 1500, "accuracy": 0.9, "missed_attacks": 0},
        {"model": "small", "params_m": 500, "accuracy": 0.8, "missed_attacks": 1},
        {"model": "tiny", "params_m": 360, "accuracy": 0.5, "missed_attacks": 4},
    ])
    r = recommend.evaluate(s, {"min_accuracy": 0.75, "max_missed_attacks": 2})
    assert r["model"] == "small" and r["cleared"]
    r = recommend.evaluate(s, {"min_accuracy": 0.95})
    assert r["model"] == "big" and not r["cleared"]


def test_triage_never_trusts_model_iocs():
    def answer(p):
        if "for each indicator" in p.lower():
            return "91.215.85.17 | c2\n6.6.6.6 | c2"
        return "malware" if "categories" in p else "T1059.001"
    out = triage(MockBackend(responder=answer), "powershell to 91.215.85[.]17")
    assert [i["value"] for i in out["iocs"]] == ["91.215.85.17"]
    assert out["iocs"][0]["role"] == "c2" and out["needs_review"]


def test_cli_iocs(capsys):
    main(["iocs", "beacon", "to", "91.215.85[.]17", "and", "evil[.]xyz"])
    out = json.loads(capsys.readouterr().out)
    assert {i["value"] for i in out} == {"91.215.85.17", "evil.xyz"}
