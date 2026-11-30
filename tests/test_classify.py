import pandas as pd

from socbench.backends import MockBackend
from socbench.tasks import classify, mitre


def test_parse_label_lab_cases():
    assert classify.parse_label("Catégorie : Brute force") == "brute_force"
    assert classify.parse_label("je pense que c'est du phishing") == "phishing"
    assert classify.parse_label("aucune idée") == "invalid"


def test_parse_label_first_occurrence_wins():
    assert classify.parse_label("Privilege-escalation, maybe malware") == "privilege_escalation"


def test_few_shot_prompt_has_examples():
    p = classify.build_prompt("x", few_shot=True)
    assert p.count("Category:") == len(classify.FEW_SHOT) + 1


def test_metrics():
    alerts = pd.DataFrame({"alert": ["a", "b", "c", "d"],
                           "label": ["malware", "normal", "phishing", "normal"]})
    answers = iter(["malware", "phishing", "normal", "dunno"])
    s, rows = classify.evaluate(MockBackend(responder=lambda p: next(answers)), alerts)
    assert s["accuracy"] == 0.25
    assert s["missed_attacks"] == 1      # phishing -> normal
    assert s["false_alarms"] == 1        # normal -> phishing
    assert s["invalid"] == 1


def test_mitre_parse_and_parent():
    assert mitre.parse_technique("The technique is t1110.003.") == "T1110.003"
    assert mitre.parse_technique("NONE") == "none"
    alerts = pd.DataFrame({"alert": ["a", "b"], "technique": ["T1110.003", "none"]})
    answers = iter(["T1110.001", "None, benign"])
    s, _ = mitre.evaluate(MockBackend(responder=lambda p: next(answers)), alerts)
    assert s["mitre_exact"] == 0.5 and s["mitre_parent"] == 1.0
