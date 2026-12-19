"""Score part matching on eval/matching_testset.csv (300 messy lines).

    python -m eval.eval_matching --mode rules     # retrieval only, free
    python -m eval.eval_matching --mode hybrid    # rules, then Claude for unsure lines

A line counts as correct when the proposed part is the true one. A line sent to
review counts as handled correctly if it was ambiguous (a person should decide),
or if the proposed part was right anyway. Claude's answers are cached in
eval/results/matching_llm_cache.jsonl, so a re-run costs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm import matcher                                    # noqa: E402
from llm.retrieval import Retriever, rule_decision         # noqa: E402
from llm.schemas import MatchDecision                      # noqa: E402

RESULTS = ROOT / "eval" / "results"
CACHE = RESULTS / "matching_llm_cache.jsonl"


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    out = {}
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec["decision"]
    return out


def cache_key(model: str, text: str, cands) -> str:
    s = model + "|" + text + "|" + ",".join(c.part_number for c in cands)
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def run(mode: str, model: str, workers: int, limit: int | None) -> dict:
    parts = pd.read_csv(ROOT / "data" / "seed" / "parts.csv", keep_default_na=False).to_dict("records")
    ts = pd.read_csv(ROOT / "eval" / "matching_testset.csv")
    if limit:
        ts = ts.head(limit)
    retr = Retriever(parts)

    searched = [retr.search(t, k=matcher.N_CANDIDATES)[1] for t in ts.messy_text]
    results: list[matcher.MatchResult | None] = [None] * len(ts)
    todo = []
    for i, (text, cands) in enumerate(zip(ts.messy_text, searched)):
        pn, review = rule_decision(cands)
        if not review or mode == "rules":
            results[i] = matcher.MatchResult(text, pn, review, "rules", "high" if not review else "low", "")
        else:
            todo.append(i)

    calls = 0
    if todo:
        cache = load_cache()
        need = [i for i in todo if cache_key(model, ts.messy_text.iloc[i], searched[i]) not in cache]
        print(f"{len(todo)} lines go to Claude ({len(need)} not cached yet), model {model}")

        def ask(i):
            return i, matcher.ask_claude(ts.messy_text.iloc[i], searched[i], model)

        if need:
            with ThreadPoolExecutor(workers) as ex, CACHE.open("a", encoding="utf-8") as f:
                for done, (i, dec) in enumerate(ex.map(ask, need), 1):
                    key = cache_key(model, ts.messy_text.iloc[i], searched[i])
                    cache[key] = dec.model_dump()
                    f.write(json.dumps({"key": key, "text": ts.messy_text.iloc[i],
                                        "decision": cache[key]}) + "\n")
                    calls += 1
                    if done % 20 == 0:
                        print(f"  {done}/{len(need)}")
        for i in todo:
            dec = MatchDecision(**cache[cache_key(model, ts.messy_text.iloc[i], searched[i])])
            results[i] = matcher.decide(ts.messy_text.iloc[i], searched[i], dec)

    df = ts.copy()
    df["proposed"] = [r.part_number for r in results]
    df["review"] = [r.needs_review for r in results]
    df["source"] = [r.source for r in results]
    df["confidence"] = [r.confidence for r in results]
    df["correct"] = df.proposed == df.true_part_number
    df["in_candidates"] = [t in {c.part_number for c in cands}
                           for t, cands in zip(df.true_part_number, searched)]
    auto = df[~df.review]
    # Review lines that do have one right answer: how often is the suggestion shown right?
    fixable = df[df.review & ~df.ambiguous]
    # Ambiguous lines are handled right only if a person gets to decide.
    df["handled_ok"] = (df.review & (df.ambiguous | df.correct)) | (~df.review & df.correct)

    def pct(x):
        return round(100 * float(x), 1)

    summary = {
        "mode": mode, "model": model if mode != "rules" else None, "rows": len(df),
        "llm_lines": len(todo), "llm_calls_this_run": calls,
        "top1_accuracy": pct(df.correct.mean()),
        "candidate_recall_at_8": pct(df.in_candidates.mean()),
        "review_rate": pct(df.review.mean()),
        "auto_accepted": int(len(auto)),
        "auto_accepted_accuracy": pct(auto.correct.mean()) if len(auto) else None,
        "wrong_auto_accepts": int((~auto.correct).sum()),
        "ambiguous_sent_to_review": pct(df[df.ambiguous].review.mean()),
        "review_lines_not_ambiguous": int(len(fixable)),
        "their_suggestion_right": pct(fixable.correct.mean()) if len(fixable) else None,
        "handled_ok": pct(df.handled_ok.mean()),
        "by_difficulty": {d: {"rows": int(len(g)), "top1": pct(g.correct.mean()),
                              "review": pct(g.review.mean())}
                          for d, g in df.groupby("difficulty")},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"matching_{mode}.csv", index=False)
    (RESULTS / f"matching_{mode}.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "hybrid"], default="hybrid")
    ap.add_argument("--model", default=matcher.MODEL)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    a = ap.parse_args(argv)
    try:
        s = run(a.mode, a.model, a.workers, a.limit)
    except matcher.LLMUnavailable as e:
        sys.exit(f"Claude API not reachable: {e}\nSign in with `ant auth login` or set "
                 "ANTHROPIC_API_KEY, or run with --mode rules.")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
