"""Generate synthetic parts, BOMs, build history and a messy-name test set.

Usage:
    python data/generate_synthetic.py            # write CSVs and load them into SQLite
    python data/generate_synthetic.py --no-load  # CSVs only
    python data/generate_synthetic.py --seed 7   # different random world

Outputs:
    data/seed/parts.csv           ~150 parts across 12 categories, with stock and lead times
    data/seed/boards.csv          6 board types (revision A)
    data/seed/bom_lines.csv       BOM lines per board
    data/seed/build_history.csv   2 years of daily build quantities per board
    eval/matching_testset.csv     300 messy part descriptions with the true part number

All manufacturer names and most MPNs are made up. Commodity part numbers
(2N7002, 1N4148W, ...) are generic and made by many vendors.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"
EVAL_DIR = ROOT / "eval"

HISTORY_START = date(2024, 12, 1)
HISTORY_DAYS = 730

# ---------------------------------------------------------------------------
# Value formatting helpers
# ---------------------------------------------------------------------------
RES_VALUES = [10, 22, 47, 100, 220, 330, 470, 1_000, 2_200, 4_700, 10_000, 22_000,
              47_000, 100_000, 1_000_000, 0, 51, 120, 680, 1_500, 3_300, 6_800, 15_000, 33_000]
CAP_VALUES_PF = [10, 22, 100, 1_000, 10_000, 100_000, 1_000_000, 4_700_000, 10_000_000, 22_000_000]
PASSIVE_PACKAGES = ["0402", "0603", "0805"]
LOCATIONS = [f"{shelf}{rack}" for shelf in "ABCD" for rack in range(1, 6)]


def fmt_res(ohms: int) -> str:
    """10000 -> '10K', 4700 -> '4.7K', 1000000 -> '1M', 0 -> '0R'."""
    if ohms == 0:
        return "0R"
    for div, unit in ((1_000_000, "M"), (1_000, "K")):
        if ohms >= div:
            v = ohms / div
            return f"{v:g}{unit}"
    return f"{ohms}R"


def fmt_res_rkm(ohms: int) -> str:
    """IEC 60062 style: 4.7K -> '4K7', 10K -> '10K', 100R -> '100R'."""
    s = fmt_res(ohms)
    if "." in s:
        num, unit = s[:-1], s[-1]
        a, b = num.split(".")
        return f"{a}{unit}{b}"
    return s


def fmt_cap(pf: int, style: str = "short") -> str:
    """100000 pF -> '100N' (short), '100nF' (long), '0.1uF' (micro)."""
    if style == "micro":
        return f"{pf / 1e6:g}uF"
    for div, unit in ((1_000_000, "u"), (1_000, "n"), (1, "p")):
        if pf >= div:
            num = f"{pf / div:g}"
            if style == "long":
                return f"{num}{unit}F"
            if "." in num:                       # 4.7u -> 4U7
                a, b = num.split(".")
                return f"{a}{unit.upper()}{b}"
            return f"{num}{unit.upper()}"
    raise ValueError(pf)


def cap_eia_code(pf: int) -> str:
    """100000 pF -> '104'. Valid for pf >= 10."""
    digits = str(int(pf))
    return digits[:2] + str(len(digits) - 2)


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------
DIODES = [("1N4148W", "Switching diode 100V 150mA", "SOD-123"),
          ("BAT54S", "Schottky dual 30V 200mA", "SOT-23"),
          ("SS34", "Schottky 40V 3A", "SMA"),
          ("SMBJ5.0A", "TVS diode 5V unidirectional", "SMB"),
          ("BZT52C3V3", "Zener 3.3V 500mW", "SOD-123"),
          ("ESD9B5.0", "ESD protection 5V bidirectional", "SOD-923"),
          ("MBR0540", "Schottky 40V 0.5A", "SOD-123"),
          ("US1M", "Fast recovery 1000V 1A", "SMA"),
          ("BAV99", "Switching diode dual series", "SOT-23"),
          ("SMAJ24A", "TVS diode 24V unidirectional", "SMA")]
TRANSISTORS = [("2N7002", "N-MOSFET 60V 115mA", "SOT-23"),
               ("BSS138", "N-MOSFET 50V 220mA logic level", "SOT-23"),
               ("MMBT3904", "NPN 40V 200mA", "SOT-23"),
               ("MMBT3906", "PNP 40V 200mA", "SOT-23"),
               ("AO3401", "P-MOSFET 30V 4A", "SOT-23"),
               ("AO3400", "N-MOSFET 30V 5.8A", "SOT-23"),
               ("SI2302", "N-MOSFET 20V 2.6A", "SOT-23"),
               ("DMG2305", "P-MOSFET 20V 4.2A", "SOT-23"),
               ("BC847", "NPN 45V 100mA", "SOT-23"),
               ("BC857", "PNP 45V 100mA", "SOT-23"),
               ("IRLML6402", "P-MOSFET 20V 3.7A", "SOT-23"),
               ("FDN340P", "P-MOSFET 20V 2A", "SOT-23")]
MCUS = [("STM32F103C8T6", "MCU ARM Cortex-M3 64KB flash", "LQFP-48"),
        ("STM32G031K8T6", "MCU ARM Cortex-M0+ 64KB flash", "LQFP-32"),
        ("ATSAMD21G18A-AU", "MCU ARM Cortex-M0+ 256KB flash", "TQFP-48"),
        ("ATMEGA328P-AU", "MCU AVR 8-bit 32KB flash", "TQFP-32"),
        ("ESP32-C3-MINI-1", "WiFi/BLE MCU module", "Module"),
        ("RP2040", "MCU dual Cortex-M0+ no flash", "QFN-56"),
        ("NRF52832-QFAA", "BLE SoC Cortex-M4F", "QFN-48"),
        ("PIC16F1847-I/SO", "MCU PIC 8-bit 14KB flash", "SOIC-18")]
POWER_ICS = [("AMS1117-3.3", "LDO 3.3V 1A", "SOT-223"),
             ("AP2112K-3.3", "LDO 3.3V 600mA", "SOT-23-5"),
             ("TPS62160DSG", "Buck converter 3-17V 1A", "WSON-8"),
             ("LM2596S-5.0", "Buck regulator 5V 3A", "TO-263-5"),
             ("MP2307DN", "Buck converter 23V 3A", "SOIC-8"),
             ("TLV1117-33", "LDO 3.3V 800mA", "SOT-223"),
             ("LM317DCYR", "Adjustable linear regulator 1.5A", "SOT-223"),
             ("TPS54331DR", "Buck converter 28V 3A", "SOIC-8"),
             ("MCP73831T-2ACI", "Li-ion charger 500mA", "SOT-23-5"),
             ("XC6206P332MR", "LDO 3.3V 200mA", "SOT-23"),
             ("MIC5219-3.3YM5", "LDO 3.3V 500mA", "SOT-23-5"),
             ("LT1763CS8-5", "Low-noise LDO 5V 500mA", "SOIC-8")]
RF_ICS = [("SX1276IMLTRT", "LoRa transceiver 137-1020MHz", "QFN-28"),
          ("CC1101RGPR", "Sub-1GHz transceiver", "QFN-20"),
          ("ADF4351BCPZ", "Wideband PLL synthesizer", "LFCSP-32"),
          ("HMC311ST89E", "InGaP HBT gain block DC-6GHz", "SOT-89"),
          ("MAX2659ELT", "GPS/GNSS LNA", "uDFN-6"),
          ("PE4259-63", "SPDT RF switch", "SC-70-6"),
          ("SKY13317-373LF", "SP3T RF switch", "QFN-16"),
          ("BGA2869", "MMIC wideband amplifier", "SOT-363")]
CONNECTORS = [("USB-C-16P-SMD", "USB Type-C receptacle 16 pin", "SMD"),
              ("MICRO-USB-B-SMD", "Micro USB B receptacle", "SMD"),
              ("HDR-2X5-1.27", "Pin header 2x5 1.27mm (SWD)", "THT"),
              ("HDR-1X4-2.54", "Pin header 1x4 2.54mm", "THT"),
              ("JST-PH-2P", "JST PH 2-pin vertical", "THT"),
              ("JST-SH-4P", "JST SH 4-pin horizontal", "SMD"),
              ("SMA-EDGE-50R", "SMA edge-launch jack 50 ohm", "Edge"),
              ("UFL-R-SMT", "U.FL coaxial receptacle", "SMD"),
              ("RJ45-MAG-THT", "RJ45 jack with magnetics", "THT"),
              ("TB-2P-5.08", "Terminal block 2-pos 5.08mm", "THT"),
              ("HDR-2X20-2.54", "Pin header 2x20 2.54mm", "THT"),
              ("FPC-24P-0.5", "FPC connector 24-pin 0.5mm", "SMD")]
CRYSTALS = [("8MHZ", "Crystal 8MHz 18pF", "3225"),
            ("12MHZ", "Crystal 12MHz 18pF", "3225"),
            ("16MHZ", "Crystal 16MHz 20pF", "3225"),
            ("25MHZ", "Crystal 25MHz 10pF", "2520"),
            ("32.768KHZ", "Crystal 32.768kHz 12.5pF", "2012"),
            ("40MHZ", "TCXO 40MHz 0.5ppm", "2016")]
MECHANICAL = [("STANDOFF-M3-10", "Standoff M3 x 10mm brass", "-"),
              ("SCREW-M3-6", "Screw M3 x 6mm pan head", "-"),
              ("SHIELD-20X20", "RF shield can 20x20mm", "SMD"),
              ("HEATSINK-TO220", "Heatsink TO-220 clip-on", "-"),
              ("FOOT-RUBBER-8", "Rubber foot 8mm", "-"),
              ("BATT-CR2032", "Battery holder CR2032", "SMD")]
LED_COLORS = ["RED", "GREEN", "BLUE", "YELLOW", "WHITE"]
INDUCTOR_VALUES = ["4.7nH", "10nH", "22nH", "1uH", "2.2uH", "4.7uH", "10uH", "22uH", "47uH", "100uH"]

MANUFACTURERS = {
    "resistor": ["Acme Passives", "Ohmtek"], "capacitor": ["Acme Passives", "Dielectra"],
    "inductor": ["Coilcraft-ish Ltd", "Magnetix"], "diode": ["DiscreteCo"], "led": ["Lumina"],
    "transistor": ["DiscreteCo"], "ic_mcu": ["(various)"], "ic_power": ["(various)"],
    "ic_rf": ["(various)"], "connector": ["ConnectAll"], "crystal": ["QuartzWorks"],
    "mechanical": ["HardwareHub"],
}
LEAD_TIMES = {  # (min, max) days
    "resistor": (5, 14), "capacitor": (5, 14), "inductor": (7, 21), "diode": (10, 30),
    "led": (10, 25), "transistor": (10, 30), "ic_mcu": (30, 60), "ic_power": (21, 56),
    "ic_rf": (35, 60), "connector": (14, 35), "crystal": (20, 40), "mechanical": (7, 21),
}
UNIT_COST = {  # (min, max) USD
    "resistor": (0.002, 0.01), "capacitor": (0.003, 0.08), "inductor": (0.03, 0.4),
    "diode": (0.02, 0.25), "led": (0.02, 0.08), "transistor": (0.02, 0.3),
    "ic_mcu": (0.8, 4.5), "ic_power": (0.1, 3.5), "ic_rf": (1.5, 12.0),
    "connector": (0.08, 2.5), "crystal": (0.12, 1.2), "mechanical": (0.03, 1.5),
}


def make_parts(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict] = []

    def add(pn, desc, cat, value, pkg, mpn):
        lo, hi = LEAD_TIMES[cat]
        clo, chi = UNIT_COST[cat]
        rows.append(dict(
            part_number=pn, description=desc, category=cat, value=value, package=pkg,
            manufacturer=rng.choice(MANUFACTURERS[cat]), mpn=mpn,
            unit_cost=round(float(rng.uniform(clo, chi)), 4),
            lead_time_days=int(rng.integers(lo, hi + 1)),
            location=f"{rng.choice(LOCATIONS)}-{int(rng.integers(1, 40)):02d}",
        ))

    # Resistors: 30 (value, package) combos; 10K 0603 always included.
    combos = [(v, p) for v in RES_VALUES for p in PASSIVE_PACKAGES if (v, p) != (10_000, "0603")]
    picks = [(10_000, "0603")] + [combos[i] for i in rng.choice(len(combos), 29, replace=False)]
    for ohms, pkg in sorted(picks):
        val = fmt_res(ohms)
        tol = "J" if ohms == 0 else "F"
        add(f"RES-{pkg}-{val}", f"Resistor {val.replace('R', '')} ohm {'jumper' if ohms == 0 else '1%'} {pkg}",
            "resistor", val, pkg, f"RC{pkg}{tol}R-07{fmt_res_rkm(ohms)}L")

    # Capacitors: 28 combos; 100nF 0603 50V always included.
    volts = {10: 50, 22: 50, 100: 50, 1_000: 50, 10_000: 50, 100_000: 50,
             1_000_000: 25, 4_700_000: 16, 10_000_000: 16, 22_000_000: 10}
    combos = [(c, p) for c in CAP_VALUES_PF for p in PASSIVE_PACKAGES if (c, p) != (100_000, "0603")]
    picks = [(100_000, "0603")] + [combos[i] for i in rng.choice(len(combos), 27, replace=False)]
    for pf, pkg in sorted(picks):
        v = volts[pf]
        diel = "C0G" if pf <= 1_000 else "X7R" if pf <= 1_000_000 else "X5R"
        short = fmt_cap(pf)
        add(f"CAP-{pkg}-{short}-{v}V", f"Capacitor {fmt_cap(pf, 'long')} {v}V {diel} {pkg}",
            "capacitor", fmt_cap(pf, "long"), pkg,
            f"CC{pkg}KR{diel}{v:02d}BB{cap_eia_code(pf)}")

    for val in INDUCTOR_VALUES:
        pkg = "0402" if val.endswith("nH") else rng.choice(["0603", "1210", "4x4mm"])
        add(f"IND-{pkg}-{val.upper()}", f"Inductor {val} {pkg}", "inductor", val, pkg,
            f"LQ{pkg.replace('x', '').replace('mm', '')}-{val.replace('.', 'R').upper()}")

    for mpn, desc, pkg in DIODES:
        add(f"DIO-{mpn}", desc, "diode", None, pkg, mpn)
    for color in LED_COLORS:
        for pkg in (["0603", "0805"] if color in ("RED", "GREEN", "BLUE") else ["0603"]):
            add(f"LED-{pkg}-{color}", f"LED {color.lower()} {pkg}", "led", color.lower(), pkg,
                f"LT-{pkg}-{color[:3]}")
    for mpn, desc, pkg in TRANSISTORS:
        add(f"Q-{mpn}", desc, "transistor", None, pkg, mpn)
    for mpn, desc, pkg in MCUS:
        add(f"IC-{mpn.split('-')[0]}", desc, "ic_mcu", None, pkg, mpn)
    for mpn, desc, pkg in POWER_ICS:
        add(f"IC-{mpn}", desc, "ic_power", None, pkg, mpn)
    for mpn, desc, pkg in RF_ICS:
        add(f"IC-{mpn}", desc, "ic_rf", None, pkg, mpn)
    for key, desc, pkg in CONNECTORS:
        add(f"CON-{key}", desc, "connector", None, pkg, f"CA-{key}")
    for key, desc, pkg in CRYSTALS:
        add(f"XTL-{key}", desc, "crystal", key.lower(), pkg, f"QW{pkg}-{key}")
    for key, desc, pkg in MECHANICAL:
        add(f"MECH-{key}", desc, "mechanical", None, pkg, f"HH-{key}")

    df = pd.DataFrame(rows)
    assert df.part_number.is_unique, "duplicate part numbers"
    return df


# ---------------------------------------------------------------------------
# Boards and BOMs
# ---------------------------------------------------------------------------
BOARDS = [
    ("RF-AMP-100", "RF power amplifier module",
     {"resistor": 8, "capacitor": 10, "inductor": 5, "ic_rf": 3, "ic_power": 2,
      "connector": 2, "transistor": 1, "diode": 1, "mechanical": 1}),
    ("MCU-CTRL-200", "Microcontroller control board",
     {"resistor": 10, "capacitor": 8, "ic_mcu": 1, "ic_power": 2, "crystal": 2,
      "connector": 3, "led": 2, "diode": 2, "transistor": 2, "mechanical": 2}),
    ("PWR-SUP-300", "DC-DC power supply",
     {"resistor": 8, "capacitor": 10, "inductor": 3, "ic_power": 3, "diode": 3,
      "transistor": 2, "connector": 2, "led": 1, "mechanical": 2}),
    ("LED-DRV-400", "Constant-current LED driver",
     {"resistor": 9, "capacitor": 6, "inductor": 2, "ic_power": 2, "diode": 2,
      "transistor": 3, "led": 3, "connector": 2}),
    ("SENS-NODE-500", "Battery-powered wireless sensor node",
     {"resistor": 8, "capacitor": 9, "inductor": 2, "ic_mcu": 1, "ic_rf": 1, "ic_power": 2,
      "crystal": 2, "connector": 2, "led": 1, "diode": 1, "mechanical": 1}),
    ("USB-BRIDGE-600", "USB to serial/SWD bridge",
     {"resistor": 7, "capacitor": 7, "ic_mcu": 1, "ic_power": 1, "crystal": 1,
      "connector": 3, "led": 2, "diode": 2, "transistor": 1}),
]
COMMON_PARTS = ["RES-0603-10K", "CAP-0603-100N-50V"]  # on every board
REFDES_PREFIX = {"resistor": "R", "capacitor": "C", "inductor": "L", "diode": "D", "led": "LED",
                 "transistor": "Q", "ic_mcu": "U", "ic_power": "U", "ic_rf": "U",
                 "connector": "J", "crystal": "Y", "mechanical": "H"}


def qty_for(category: str, rng: np.random.Generator) -> int:
    if category in ("resistor", "capacitor"):
        return int(min(1 + rng.geometric(0.3), 16))
    if category == "inductor":
        return int(rng.integers(1, 4))
    if category == "mechanical":
        return int(rng.integers(1, 5))
    if category.startswith("ic_"):
        return 1
    return int(rng.integers(1, 3))


def make_boms(parts: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    boards, lines = [], []
    by_cat = {c: g.part_number.tolist() for c, g in parts.groupby("category")}
    cat_of = dict(zip(parts.part_number, parts.category))
    for name, desc, mix in BOARDS:
        boards.append(dict(name=name, revision="A", description=desc))
        chosen: list[str] = list(COMMON_PARTS)
        for cat, n in mix.items():
            pool = [p for p in by_cat[cat] if p not in chosen]
            chosen += list(rng.choice(pool, size=min(n, len(pool)), replace=False))
        counters: dict[str, int] = {}
        for pn in chosen:
            cat = cat_of[pn]
            q = qty_for(cat, rng) + (6 if pn in COMMON_PARTS else 0)
            prefix = REFDES_PREFIX[cat]
            start = counters.get(prefix, 0) + 1
            counters[prefix] = start + q - 1
            refdes = ",".join(f"{prefix}{i}" for i in range(start, start + q))
            lines.append(dict(board_name=name, revision="A", part_number=pn,
                              qty_per_board=q, refdes=refdes))
    return pd.DataFrame(boards), pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# Build history
# ---------------------------------------------------------------------------
WEEKDAY_FACTOR = np.array([1.0, 1.05, 1.05, 1.0, 0.9, 0.08, 0.0])  # Mon..Sun


def make_build_history(boards: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Daily build quantity per board: trend x weekly x yearly x promo x NB noise."""
    dates = pd.date_range(HISTORY_START, periods=HISTORY_DAYS, freq="D")
    t_years = np.arange(HISTORY_DAYS) / 365.0
    doy = dates.day_of_year.to_numpy()
    frames = []
    for name in boards.name:
        base = rng.uniform(3, 15)
        growth = rng.uniform(-0.10, 0.40)             # per year, linear
        amp, phase = rng.uniform(0.15, 0.35), rng.uniform(0, 2 * np.pi)
        mu = base * (1 + growth * t_years)
        mu *= 1 + amp * np.sin(2 * np.pi * doy / 365.25 + phase)
        mu *= WEEKDAY_FACTOR[dates.day_of_week.to_numpy()]
        promo = np.ones(HISTORY_DAYS)
        for _ in range(int(rng.integers(8, 13))):     # ~4-6 spikes per year
            start, length = int(rng.integers(0, HISTORY_DAYS - 10)), int(rng.integers(3, 11))
            promo[start:start + length] *= rng.uniform(1.6, 2.8)
        mu *= promo
        mu = np.clip(mu, 1e-6, None)
        k = 5.0                                       # NB dispersion: var = mu + mu^2/k
        qty = rng.negative_binomial(k, k / (k + mu))
        qty[rng.random(HISTORY_DAYS) < 0.01] = 0      # line-down days
        frames.append(pd.DataFrame({"date": dates.date, "board_name": name, "quantity": qty}))
    return pd.concat(frames, ignore_index=True)


def set_initial_stock(parts: pd.DataFrame, bom: pd.DataFrame, history: pd.DataFrame,
                      rng: np.random.Generator) -> pd.DataFrame:
    """on_hand = recent daily usage x days of cover; ~12% of used parts deliberately low."""
    last_date = history.date.max()
    recent = history[history.date > last_date - timedelta(days=90)]
    board_rate = recent.groupby("board_name").quantity.sum() / 90
    usage = (bom.assign(rate=bom.board_name.map(board_rate) * bom.qty_per_board)
             .groupby("part_number").rate.sum())
    parts = parts.copy()
    on_hand = []
    for pn in parts.part_number:
        if pn in usage.index and usage[pn] > 0:
            cover = rng.uniform(2, 10) if rng.random() < 0.12 else rng.uniform(20, 90)
            on_hand.append(int(round(usage[pn] * cover)))
        else:
            on_hand.append(int(rng.integers(0, 500)))
    parts["on_hand"] = on_hand
    return parts


# ---------------------------------------------------------------------------
# Messy names
# ---------------------------------------------------------------------------
def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 4:
        return s
    i = int(rng.integers(1, len(s) - 1))
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        return s[:i - 1] + s[i] + s[i - 1] + s[i + 1:]
    if op == "drop":
        return s[:i] + s[i + 1:]
    return s[:i] + s[i] + s[i:]


def _decorate(s: str, rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.15:
        s = f"{int(rng.choice([10, 50, 100, 250, 1000]))}x {s}"
    elif r < 0.25:
        s = f"{s} (cut tape)"
    elif r < 0.30:
        s = f"  {s}  "
    case = rng.random()
    return s.lower() if case < 0.35 else s.upper() if case < 0.5 else s


def messy_variants(part: pd.Series) -> list[tuple[str, bool]]:
    """Candidate messy strings for a part, each flagged True if it omits the package."""
    cat, pkg, mpn = part.category, part.package, part.mpn
    if cat == "resistor":
        v = part.value
        vr = v[:-1] if v.endswith("R") and v != "0R" else v
        return [(f"{vr} res", True), (f"resistor {vr.lower()} {pkg}", False),
                (f"{vr} ohm 1% {pkg}", False), (f"R {fmt_res_rkm_str(v)} {pkg}", False),
                (mpn, False), (f"{vr}R {pkg} SMD resistor", False)]
    if cat == "capacitor":
        long = part.value                               # e.g. '100nF'
        pf = parse_cap_pf(long)
        volts = part.part_number.split("-")[-1]
        return [(f"{long} {pkg}", False), (f"{fmt_cap(pf, 'micro')} cap {volts}", True),
                (f"cap {long[:-1].lower()} {pkg} {volts}", False),
                (f"{cap_eia_code(pf)} {pkg} ceramic", False), (mpn, False),
                (f"MLCC {long} {volts} {pkg}", False)]
    if cat == "inductor":
        return [(f"inductor {part.value} {pkg}", False), (f"{part.value} ind", True), (mpn, False)]
    if cat == "led":
        return [(f"{part.value} led {pkg}", False), (f"LED {part.value}", True), (mpn, False)]
    if cat == "crystal":
        return [(f"xtal {part.value}", False), (part.description, False), (mpn, False)]
    # Named parts: MPN, MPN without suffix, description fragment
    base = mpn.rsplit("-", 1)[0] if "-" in mpn else mpn
    return [(mpn, False), (base, False), (f"{part.description} {pkg}", False),
            (f"{base} {part.description.split()[0].lower()}", False)]


def fmt_res_rkm_str(v: str) -> str:
    """'4.7K' -> '4K7'."""
    if "." in v:
        num, unit = v[:-1], v[-1]
        a, b = num.split(".")
        return f"{a}{unit}{b}"
    return v


def parse_cap_pf(long: str) -> int:
    mult = {"p": 1, "n": 1_000, "u": 1_000_000}
    return int(round(float(long[:-2]) * mult[long[-2]]))


def make_messy_testset(parts: pd.DataFrame, rng: np.random.Generator, n: int = 300) -> pd.DataFrame:
    weights = parts.category.map({"resistor": 3.0, "capacitor": 3.0}).fillna(1.0).to_numpy()
    weights = weights / weights.sum()
    # A string that omits the package is ambiguous if another part shares the value.
    value_counts = parts.groupby(["category", "value"]).size()
    rows = []
    for _ in range(n):
        part = parts.iloc[int(rng.choice(len(parts), p=weights))]
        text, omits_pkg = messy_variants(part)[int(rng.integers(0, len(messy_variants(part))))]
        has_typo = rng.random() < 0.2
        if has_typo:
            text = _typo(text, rng)
        text = _decorate(text, rng)
        ambiguous = bool(omits_pkg and part.value is not None
                         and value_counts.get((part.category, part.value), 1) > 1)
        difficulty = "hard" if (has_typo or ambiguous) else "easy" if text.strip().upper() == str(part.mpn).upper() else "medium"
        rows.append(dict(messy_text=text, true_part_number=part.part_number,
                         category=part.category, ambiguous=ambiguous, has_typo=has_typo,
                         difficulty=difficulty))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-load", action="store_true", help="write CSVs only, don't touch the DB")
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    parts = make_parts(rng)
    boards, bom = make_boms(parts, rng)
    history = make_build_history(boards, rng)
    parts = set_initial_stock(parts, bom, history, rng)
    messy = make_messy_testset(parts, rng)

    SEED_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    parts.to_csv(SEED_DIR / "parts.csv", index=False, encoding="utf-8")
    boards.to_csv(SEED_DIR / "boards.csv", index=False, encoding="utf-8")
    bom.to_csv(SEED_DIR / "bom_lines.csv", index=False, encoding="utf-8")
    history.to_csv(SEED_DIR / "build_history.csv", index=False, encoding="utf-8")
    messy.to_csv(EVAL_DIR / "matching_testset.csv", index=False, encoding="utf-8")

    print(f"parts: {len(parts)} across {parts.category.nunique()} categories")
    print(f"boards: {len(boards)}, BOM lines: {len(bom)}")
    print(f"build history: {len(history)} rows, {history.date.min()} .. {history.date.max()}")
    print(f"messy test set: {len(messy)} rows ({messy.ambiguous.sum()} ambiguous, {messy.has_typo.sum()} with typos)")

    if not args.no_load:
        sys.path.insert(0, str(ROOT))
        from app.seed import load_seed

        counts = load_seed(SEED_DIR)
        print(f"loaded into SQLite: {counts}")


if __name__ == "__main__":
    main()
