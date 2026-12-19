"""Part matching: value parsing, retrieval, decisions and the API. Claude is mocked."""
import pytest

from llm import matcher
from llm.retrieval import Retriever, cap_pf, ind_nh, parse_query, res_ohms, rule_decision
from llm.schemas import MatchDecision

CATALOG = [
    dict(part_number=f"RES-{pkg}-10K", description=f"Resistor 10K ohm 1% {pkg}", category="resistor",
         value="10K", package=pkg, mpn=f"RC{pkg}FR-0710KL") for pkg in ("0402", "0603", "0805")
] + [
    dict(part_number="RES-0603-4.7K", description="Resistor 4.7K ohm 1% 0603", category="resistor",
         value="4.7K", package="0603", mpn="RC0603FR-074K7L"),
    dict(part_number="CAP-0603-100N-50V", description="Capacitor 100nF 50V X7R 0603",
         category="capacitor", value="100nF", package="0603", mpn="CL10B104KB8NNNC"),
    dict(part_number="CAP-0805-22U-10V", description="Capacitor 22uF 10V X5R 0805",
         category="capacitor", value="22uF", package="0805", mpn="CL21A226MPQNNNE"),
    dict(part_number="DIO-BAT54S", description="Schottky dual 30V 200mA", category="diode",
         value="", package="SOT-23", mpn="BAT54S"),
]


@pytest.mark.parametrize("s,ohms", [("10K", 10_000), ("4K7", 4_700), ("4.7K", 4_700),
                                     ("100R", 100), ("0R", 0), ("1M", 1e6), ("4.7KR", 4_700)])
def test_res_ohms(s, ohms):
    assert res_ohms(s) == ohms


@pytest.mark.parametrize("s,pf", [("100nF", 1e5), ("0.1uF", 1e5), ("100N", 1e5), ("4U7", 4.7e6),
                                   ("104", 1e5), ("226", 22e6), ("10pF", 10)])
def test_cap_pf(s, pf):
    assert cap_pf(s) == pytest.approx(pf)


def test_ind_nh():
    assert ind_nh("4.7nH") == pytest.approx(4.7) and ind_nh("2R2UH") == pytest.approx(2200)


def test_parse_query_strips_noise_and_reads_typo_package():
    q = parse_query("100x R 4K7 063 (cut tape)", {"0402", "0603", "0805"})
    assert (q.category, q.value, q.package, q.package_fuzzy) == ("resistor", 4700, "0603", True)


@pytest.mark.parametrize("text,expected", [
    ("RC0603FR-074K7L", "RES-0603-4.7K"),          # exact MPN
    ("R 4K7 0603", "RES-0603-4.7K"),               # RKM value
    ("104 0603 ceramic", "CAP-0603-100N-50V"),     # EIA code
    ("226 0805 cap", "CAP-0805-22U-10V"),
    ("BAT54S schottky", "DIO-BAT54S"),
])
def test_clear_lines_are_auto_accepted(text, expected):
    _, cands = Retriever(CATALOG).search(text)
    pn, review = rule_decision(cands)
    assert (pn, review) == (expected, False)


def test_missing_package_goes_to_review():
    _, cands = Retriever(CATALOG).search("10K res")
    _, review = rule_decision(cands)
    assert review
    assert {c.part_number for c in cands[:3]} == {"RES-0402-10K", "RES-0603-10K", "RES-0805-10K"}


def test_llm_confidence_decides_accept_suggest_or_fallback():
    _, cands = Retriever(CATALOG).search("10K res")
    top = cands[0].part_number
    other = next(c.part_number for c in cands if c.part_number != top)

    def dec(pn, conf):
        return matcher.decide("10K res", cands, MatchDecision(part_number=pn, confidence=conf, reason="r"))

    high = dec(other, "high")                     # accepted outright
    assert high.part_number == other and not high.needs_review and high.source == "llm"
    medium = dec(other, "medium")                 # Claude's pick, but a person confirms
    assert medium.part_number == other and medium.needs_review and medium.source == "llm"
    low = dec(None, "low")                        # rules' guess kept as the suggestion
    assert low.part_number == top and low.needs_review and low.source == "rules"
    invented = dec("RES-9999-10K", "high")        # not a candidate: never accepted
    assert invented.part_number == top and invented.needs_review
    assert "not a candidate" in invented.reason


def test_api_match_rules_and_llm(seeded, monkeypatch):
    client, _ = seeded
    calls = []

    def fake_claude(text, cands, model=matcher.MODEL):
        calls.append(text)
        return MatchDecision(part_number=None, confidence="low", reason="unclear")

    monkeypatch.setattr(matcher, "ask_claude", fake_claude)
    r = client.post("/match", json={"lines": ["RES-0603-10K", "something vague"]})
    assert r.status_code == 200, r.text
    body = r.json()
    first, second = body["results"]
    assert first["part_number"] == "RES-0603-10K" and not first["needs_review"]
    assert second["needs_review"] and body["llm_used"]
    assert calls == ["something vague"]                 # Claude only sees the unsure line


def test_api_match_without_credentials_falls_back(seeded, monkeypatch):
    client, _ = seeded

    def no_creds(*a, **k):
        raise matcher.LLMUnavailable("no key")

    monkeypatch.setattr(matcher, "ask_claude", no_creds)
    body = client.post("/match", json={"lines": ["something vague"]}).json()
    assert not body["llm_used"] and "ant auth login" in body["note"]
    assert body["results"][0]["needs_review"]
