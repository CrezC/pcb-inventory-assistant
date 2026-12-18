from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Part
from llm import matcher
from llm.retrieval import Retriever

router = APIRouter(prefix="/match", tags=["part matching"])


class MatchIn(BaseModel):
    lines: list[str] = Field(min_length=1, max_length=200,
                             examples=[["10x RC0603FR-0710KL", "100nF 0402", "10K res"]])
    use_llm: bool = Field(True, description="Ask Claude about lines the rules can't settle.")


class MatchOut(BaseModel):
    llm_used: bool
    note: str | None = None
    results: list[dict]


@router.post("", response_model=MatchOut)
def match(body: MatchIn, db: Session = Depends(get_db)):
    """Match messy part descriptions (invoice lines, customer BOM rows) to inventory parts.

    Each result says which part it matched, whether a person should check it
    (`needs_review`), and whether the rules or Claude decided (`source`).
    Nothing is written to the database.
    """
    cols = ("part_number", "description", "category", "value", "package", "mpn")
    parts = [{c: getattr(p, c) for c in cols} for p in db.scalars(select(Part))]
    retr = Retriever(parts)
    lines = [ln for ln in body.lines if ln.strip()]

    first = [matcher.match_line(ln, retr, use_llm=False) for ln in lines]
    unsure = [i for i, r in enumerate(first) if r.needs_review]
    note, llm_used = None, False
    if body.use_llm and unsure:
        try:
            with ThreadPoolExecutor(6) as ex:
                done = list(ex.map(lambda i: matcher.match_line(lines[i], retr), unsure))
            for i, r in zip(unsure, done):
                first[i] = r
            llm_used = True
        except matcher.LLMUnavailable:
            note = ("Claude API not reachable (no credentials?), so unsure lines were left "
                    "for review. Sign in with `ant auth login` or set ANTHROPIC_API_KEY.")
    return MatchOut(llm_used=llm_used, note=note, results=[r.as_dict() for r in first])
