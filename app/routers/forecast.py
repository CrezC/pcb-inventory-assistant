import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Board
from app.schemas import BoardForecastOut, ReorderLineOut
from app.services import forecasting, reorder
from ml.backtest import SUMMARY_JSON
from ml.models import MODEL_NAMES

router = APIRouter(prefix="/forecast", tags=["forecast & reorder"])

ModelParam = Query(None, description=f"One of {MODEL_NAMES}. Default: the backtest winner.")


def _model(model: str | None) -> str:
    model = model or forecasting.default_model()
    if model not in MODEL_NAMES:
        raise HTTPException(422, f"unknown model {model!r}; choose from {list(MODEL_NAMES)}")
    return model


def _run(fn):
    try:
        return fn()
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ImportError as e:
        raise HTTPException(503, f"model library not installed: {e.name}")


@router.get("/models")
def models():
    """Available models and the latest backtest summary (run `python -m ml.backtest`)."""
    summary = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else None
    return {"models": list(MODEL_NAMES), "default": forecasting.default_model(), "backtest": summary}


@router.get("/boards/{board_id}", response_model=BoardForecastOut)
def board_forecast(board_id: int, weeks: int = Query(8, ge=1, le=26), model: str | None = ModelParam,
                   history_weeks: int = Query(12, ge=0, le=104), db: Session = Depends(get_db)):
    """Weekly build forecast for one board, with recent actuals for context."""
    if db.get(Board, board_id) is None:
        raise HTTPException(404, f"board {board_id} not found")
    model = _model(model)
    fc = _run(lambda: forecasting.forecast_boards(db, model, weeks))
    hist = forecasting.weekly_history(db)
    hist = hist[hist.board == board_id].tail(history_weeks)
    fc = fc[fc.board == board_id]
    return {
        "board_id": board_id, "model": model,
        "history": [{"week": w.date(), "quantity": float(y)} for w, y in zip(hist.week, hist.y)],
        "forecast": [{"week": w.date(), "quantity": round(float(y), 1)} for w, y in zip(fc.week, fc.yhat)],
    }


@router.get("/reorder", response_model=list[ReorderLineOut])
def reorder_suggestions(model: str | None = ModelParam,
                        z: float = Query(reorder.Z_95, ge=0, le=4,
                                         description="Safety factor for A parts (all parts if abc=false); 1.65 ~ 95%"),
                        sigma: Literal["model", "naive"] = Query(
                            "model", description="Safety stock from the model's own backtest error, or naive error"),
                        abc: bool = Query(True, description="Service level and lot size by ABC class"),
                        review_days: int = Query(reorder.REVIEW_DAYS, ge=1, le=60),
                        cycle_days: int = Query(reorder.CYCLE_DAYS, ge=1, le=180),
                        only_reorder: bool = Query(True, description="Only parts that need ordering now"),
                        db: Session = Depends(get_db)):
    """What to order now: forecast demand over lead time + safety stock vs stock position.

    Position = on_hand - stock reserved by planned build orders. Open purchase
    orders are not tracked yet, so a part already on order shows up again.
    The first call per model with sigma=model backtests it (xgb ~20 s, prophet ~1 min);
    later calls are cached.
    """
    model = _model(model)
    lines = _run(lambda: forecasting.reorder_report(db, model, z, review_days, cycle_days, sigma, abc))
    return [line for line in reorder.as_dicts(lines) if line["reorder_now"] or not only_reorder]
