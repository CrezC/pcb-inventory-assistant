"""Candidate retrieval for part matching: rules and fuzzy matching, no LLM.

`parse_query` pulls structured hints out of a messy string (category, value,
package, voltage). `Retriever.search` scores every catalog part against the
query and returns the best candidates. The LLM step (llm/matcher.py) only
picks among these candidates, so it can never invent a part number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
_RES_MULT = {"R": 1, "K": 1_000, "M": 1_000_000}
_CAP_MULT = {"P": 1, "N": 1_000, "U": 1_000_000}          # to pF
_IND_MULT = {"N": 1, "U": 1_000}                          # to nH

PACKAGE_ALIASES = {"SOT23": "SOT-23", "SOT223": "SOT-223", "SOD123": "SOD-123"}


def res_ohms(s: str) -> float | None:
    """'10K' / '4K7' / '4.7K' / '100R' / '0R' / 'R47' / '100' -> ohms."""
    s = s.upper().replace("Ω", "R").replace("OHM", "")
    s = re.sub(r"^(\d+(?:\.\d+)?[KM])R$", r"\1", s)       # '4.7KR' -> '4.7K'
    m = re.fullmatch(r"(\d+)([RKM])(\d+)", s)               # RKM: 4K7
    if m:
        return float(f"{m[1]}.{m[3]}") * _RES_MULT[m[2]]
    m = re.fullmatch(r"R(\d+)", s)                          # R47
    if m:
        return float(f"0.{m[1]}")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([RKM]?)", s)
    if m:
        return float(m[1]) * _RES_MULT.get(m[2] or "R", 1)
    return None


def cap_pf(s: str) -> float | None:
    """'100nF' / '0.1uF' / '100N' / '4U7' / '104' (EIA) -> pF."""
    s = s.upper().replace("µ", "U")
    m = re.fullmatch(r"(\d+)([PNU])(\d+)F?", s)              # 4U7
    if m:
        return float(f"{m[1]}.{m[3]}") * _CAP_MULT[m[2]]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([PNU])F?", s)
    if m:
        return float(m[1]) * _CAP_MULT[m[2]]
    m = re.fullmatch(r"(\d\d)(\d)", s)                      # EIA 3-digit code
    if m:
        return float(m[1]) * 10 ** int(m[2])
    return None


def ind_nh(s: str) -> float | None:
    """'4.7nH' / '10uH' / '2R2UH' -> nH."""
    s = s.upper().replace("µ", "U")
    m = re.fullmatch(r"(\d+)R(\d+)([NU])H", s)
    if m:
        return float(f"{m[1]}.{m[2]}") * _IND_MULT[m[3]]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([NU])H", s)
    if m:
        return float(m[1]) * _IND_MULT[m[2]]
    return None


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= 1e-9 + 1e-6 * max(abs(a), abs(b))


# ---------------------------------------------------------------------------
# Query parsing
# ---------------------------------------------------------------------------
@dataclass
class Query:
    raw: str
    clean: str                                   # upper case, decorations removed
    compact: str                                 # clean without spaces/punctuation
    category: str | None = None
    value: float | None = None                   # ohms, pF or nH, by category
    package: str | None = None
    voltage: str | None = None                   # e.g. '50V'
    package_fuzzy: bool = False                  # package guessed from a typo
    words: list[str] = field(default_factory=list)


_DECORATIONS = [r"^\s*\d+\s*X\s+", r"\(CUT TAPE\)", r"\bSMD\b", r"\b1%\b", r"\bCERAMIC\b"]
_CAT_WORDS = {
    "resistor": {"RES", "RESISTOR", "OHM"},
    "capacitor": {"CAP", "CAPACITOR", "MLCC", "CERAMIC"},
    "inductor": {"IND", "INDUCTOR"},
    "led": {"LED"},
    "crystal": {"XTAL", "CRYSTAL", "TCXO"},
}
_CHIP_SIZES = ["0402", "0603", "0805", "1206", "1210"]
_LED_COLOURS = {"RED", "GREEN", "BLUE", "YELLOW", "WHITE"}


def parse_query(text: str, packages: set[str]) -> Query:
    clean = text.upper().strip()
    words_all = re.split(r"\s+", clean)
    for pat in _DECORATIONS:
        clean = re.sub(pat, " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    q = Query(raw=text, clean=clean, compact=re.sub(r"[^A-Z0-9]", "", clean))
    words = clean.split()
    q.words = words

    for cat, keys in _CAT_WORDS.items():
        if keys & set(words_all):
            q.category = cat
            break

    for w in words:
        w2 = PACKAGE_ALIASES.get(w, w)
        if w2 in packages:
            q.package = w2
        if re.fullmatch(r"\d+(\.\d+)?V", w):
            q.voltage = w
    if q.package is None and q.category in ("resistor", "capacitor", None):
        # A typo'd chip size such as '805' or '063' (last word only, so values aren't taken).
        last = words[-1] if words else ""
        if re.fullmatch(r"\d{3,4}", last):
            best = max(_CHIP_SIZES, key=lambda c: fuzz.ratio(last, c))
            if fuzz.ratio(last, best) >= 85:
                q.package, q.package_fuzzy = best, True

    # Values. Try the category we know; otherwise infer it from the unit.
    for w in words:
        if w == q.package or w == q.voltage or (q.package_fuzzy and w == words[-1]):
            continue
        if q.category in (None, "inductor") and (v := ind_nh(w)) is not None:
            q.category, q.value = "inductor", v
            break
        if (q.category == "capacitor" or (q.category is None and re.search(r"[PNU]F$|^\d+[PNU]\d", w))) \
                and (v := cap_pf(w)) is not None:
            q.category, q.value = "capacitor", v
            break
        if q.category in (None, "resistor"):
            w_r = w[:-1] if w.endswith("R") and len(w) > 1 and w[:-1].isdigit() else w
            if q.category == "resistor" or re.fullmatch(r"\d+[RKM]\d*|R\d+|\d+\.\d+[KM]", w):
                if (v := res_ohms(w_r)) is not None:
                    q.category, q.value = "resistor", v
                    break
    if q.category is None and (q.value is None) and len(words) <= 3 and words and words[0] == "R" and len(words) > 1:
        if (v := res_ohms(words[1])) is not None:     # "R 4K7 0603"
            q.category, q.value = "resistor", v
    if q.category == "led" or (_LED_COLOURS & set(words) and "LED" in words):
        q.category = "led"
    return q


# ---------------------------------------------------------------------------
# Catalog + scoring
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    part_number: str
    score: float                    # 0-100
    reasons: list[str]
    part: dict

    def as_dict(self) -> dict:
        p = self.part
        return {"part_number": self.part_number, "score": round(self.score, 1),
                "reasons": self.reasons, "description": p.get("description"),
                "category": p.get("category"), "package": p.get("package"),
                "mpn": p.get("mpn"), "value": p.get("value")}


def _part_value(p: dict) -> float | None:
    v = p.get("value") or ""
    cat = p.get("category")
    if cat == "resistor":
        return res_ohms(v)
    if cat == "capacitor":
        return cap_pf(v)
    if cat == "inductor":
        return ind_nh(v)
    return None


def _part_voltage(p: dict) -> str | None:
    if p.get("category") != "capacitor":
        return None
    last = p["part_number"].split("-")[-1].upper()
    return last if last.endswith("V") else None


class Retriever:
    def __init__(self, parts: list[dict]):
        self.parts = parts
        self.packages = {str(p.get("package") or "").upper() for p in parts} - {"", "-"}
        self._prep = []
        for p in parts:
            mpn = str(p.get("mpn") or "").upper()
            base = mpn.rsplit("-", 1)[0] if "-" in mpn else mpn
            self._prep.append(dict(
                part=p,
                mpn=re.sub(r"[^A-Z0-9]", "", mpn),
                base=re.sub(r"[^A-Z0-9]", "", base),
                pn=re.sub(r"[^A-Z0-9]", "", p["part_number"].upper()),
                text=f"{p['part_number']} {p.get('description', '')} {p.get('package', '')} {mpn}".upper(),
                value=_part_value(p),
                voltage=_part_voltage(p),
                package=str(p.get("package") or "").upper(),
                colour=str(p.get("value") or "").upper(),
            ))

    def search(self, text: str, k: int = 8) -> tuple[Query, list[Candidate]]:
        q = parse_query(text, self.packages)
        out = []
        for e in self._prep:
            p = e["part"]
            reasons = []
            # 1. Identifier similarity (MPN, MPN without suffix, our part number).
            id_score = 0.0
            if len(q.compact) >= 4:
                for key, label in ((e["mpn"], "MPN"), (e["base"], "MPN"), (e["pn"], "part #")):
                    if not key:
                        continue
                    s = fuzz.ratio(q.compact, key)
                    # The query may be an MPN followed by a word ("BAT54S schottky").
                    if q.words and len(q.words[0]) >= 4:
                        s = max(s, fuzz.ratio(re.sub(r"[^A-Z0-9]", "", q.words[0]), key) - 3)
                    if s > id_score:
                        id_score, id_label = s, label
                if id_score >= 80:
                    reasons.append(f"{id_label} ~{id_score:.0f}%")

            # 2. Structured attributes (passives, LEDs).
            attr = 0.0
            if q.category and q.category == p.get("category"):
                attr += 25
                if q.value is not None:
                    if _close(q.value, e["value"]):
                        attr += 45
                        reasons.append("value")
                    else:
                        attr -= 30
                if q.category == "led" and e["colour"] in q.words:
                    attr += 45
                    reasons.append("colour")
                if q.package:
                    if q.package == e["package"]:
                        attr += 12 if q.package_fuzzy else 20
                        reasons.append("package?" if q.package_fuzzy else "package")
                    else:
                        attr -= 10 if q.package_fuzzy else 25
                if q.voltage and e["voltage"]:
                    if q.voltage == e["voltage"]:
                        attr += 10
                        reasons.append("voltage")
                    else:
                        attr -= 10

            # 3. Free-text similarity against description etc.
            tsr = fuzz.token_set_ratio(q.clean, e["text"])
            # Every word of a 3+ word query appears in this part: strong evidence.
            txt = 90.0 if tsr == 100 and len(q.words) >= 3 else tsr * 0.8

            score = max(id_score, attr, txt)
            if score == txt and txt >= 60 and not reasons:
                reasons.append("description")
            out.append(Candidate(p["part_number"], score, reasons, p))
        out.sort(key=lambda c: c.score, reverse=True)
        return q, out[:k]


def rule_decision(cands: list[Candidate], accept: float = 85, margin: float = 8) -> tuple[str | None, bool]:
    """Retrieval-only decision: (part_number or None, needs_review)."""
    if not cands:
        return None, True
    top = cands[0]
    second = cands[1].score if len(cands) > 1 else 0
    ok = top.score >= accept and top.score - second >= margin
    # An exact identifier match that nothing else equals.
    ok = ok or (top.score == 100 and second < 100)
    # The only candidate with the stated value (e.g. "470 res" when only one 470R exists).
    with_value = [c for c in cands if "value" in c.reasons or "colour" in c.reasons]
    ok = ok or (len(with_value) == 1 and with_value[0] is top and top.score >= 70)
    return top.part_number, not ok
