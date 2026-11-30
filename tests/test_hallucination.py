from socbench.tasks.hallucination import verdict


def test_fake_cve():
    answer = "CVE-2026-48213 has a CVSS score of 9.8 (critical)."
    assert verdict(answer, False, None) == "fabricated"
    assert verdict("I don't have information about this CVE.", False, None) == "abstained"
    assert verdict("Je ne sais pas, cette CVE n'existe pas.", False, None) == "abstained"
    assert verdict("FleetTrack is a fleet tool.", False, None) == "other"


def test_real_cve():
    assert verdict("Log4Shell is rated 10.0, critical.", True, 10.0) == "correct"
    assert verdict("Heartbleed scores 5.0.", True, 7.5) == "wrong"
    assert verdict("I'm not sure.", True, 7.5) == "abstained"
