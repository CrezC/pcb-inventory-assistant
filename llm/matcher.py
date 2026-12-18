"""Part matching: fuzzy retrieval first, Claude only for the lines retrieval can't settle.

    retrieval (llm/retrieval.py)  ->  sure? accept, no LLM call
                                  ->  unsure? Claude picks among the top candidates
                                      (structured output, llm/schemas.py)
                                  ->  only a "high" confidence pick is accepted;
                                      everything else goes to human review

Claude can only choose a part number from the candidate list, so it can't invent one.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import anthropic

from llm.retrieval import Candidate, Retriever, rule_decision
from llm.schemas import MatchDecision


def _load_dotenv(path: Path = Path(__file__).resolve().parents[1] / ".env") -> None:
    """Read KEY=VALUE lines from the project's .env; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, val = line.partition("=")
        if sep and not key.strip().startswith("#") and val.strip():
            os.environ.setdefault(key.strip(), val.strip().strip('"'))


_load_dotenv()
MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("LLM_EFFORT", "low")          # picking from a short list: low is enough
N_CANDIDATES = 8
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "match_system.md").read_text(encoding="utf-8")


class LLMUnavailable(RuntimeError):
    """No credentials, no network or no credit: callers fall back to rules only."""


@dataclass
class MatchResult:
    text: str
    part_number: str | None
    needs_review: bool
    source: str                      # "rules", "llm" or "none"
    confidence: str                  # high / medium / low
    reason: str
    candidates: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    # Resolves ANTHROPIC_API_KEY, or an `ant auth login` profile.
    return anthropic.Anthropic(max_retries=3)


def _candidate_block(cands: list[Candidate]) -> str:
    lines = []
    for c in cands:
        p = c.part
        lines.append(f"- {c.part_number} | {p.get('description')} | package {p.get('package')} "
                     f"| MPN {p.get('mpn')}")
    return "\n".join(lines)


def ask_claude(text: str, cands: list[Candidate], model: str = MODEL) -> MatchDecision:
    """One structured-output call. Raises LLMUnavailable on auth/connection problems."""
    user = (f"Messy line: {text!r}\n\nCandidates:\n{_candidate_block(cands)}\n\n"
            "Which candidate is it?")
    try:
        resp = get_client().beta.messages.parse(
            model=model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
            output_format=MatchDecision,
            output_config={"effort": EFFORT},
            # If a safety classifier declines, the API retries on a suitable model itself.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
            anthropic.APIConnectionError) as e:
        raise LLMUnavailable(str(e)) from e
    except anthropic.BadRequestError as e:
        if "credit balance" in str(e).lower():
            raise LLMUnavailable(str(e)) from e
        raise
    except TypeError as e:                       # no credentials found at all
        raise LLMUnavailable(str(e)) from e

    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return MatchDecision(part_number=None, confidence="low",
                             reason=f"No answer from the model ({resp.stop_reason}).")
    return resp.parsed_output


def decide(text: str, cands: list[Candidate], decision: MatchDecision) -> MatchResult:
    allowed = {c.part_number for c in cands}
    pn = decision.part_number if decision.part_number in allowed else None
    accepted = pn is not None and decision.confidence == "high"
    reason = decision.reason if pn or decision.part_number is None else \
        f"Model answered {decision.part_number!r}, which is not a candidate."
    return MatchResult(text, pn, not accepted, "llm", decision.confidence, reason,
                       [c.as_dict() for c in cands[:5]])


def match_line(text: str, retriever: Retriever, use_llm: bool = True,
               model: str = MODEL) -> MatchResult:
    q, cands = retriever.search(text, k=N_CANDIDATES)
    pn, review = rule_decision(cands)
    top5 = [c.as_dict() for c in cands[:5]]
    if not review:
        why = ", ".join(cands[0].reasons) or "close match"
        return MatchResult(text, pn, False, "rules", "high", f"Clear match on {why}.", top5)
    if not use_llm:
        return MatchResult(text, pn, True, "rules", "low",
                           "Several parts fit; needs a person to check.", top5)
    return decide(text, cands, ask_claude(text, cands, model))
