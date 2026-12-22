from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Board, CompletedBuild, Order, Part
from app.schemas import BuildCheckOut, BuildCheckRequest, OrderCreate, OrderOut, PlanCheckRequest
from app.services.shortage import check_build, check_plan
from app.services.stock import apply_movement

router = APIRouter(prefix="/builds", tags=["builds"])


@router.post("/check", response_model=BuildCheckOut)
def check(body: BuildCheckRequest, db: Session = Depends(get_db)):
    """Can we build `quantity` of this board from stock on hand?"""
    try:
        return check_build(db, body.board_id, body.quantity, body.include_open_orders).to_dict()
    except LookupError as e:
        raise HTTPException(404, str(e))


@router.post("/check-plan", response_model=BuildCheckOut)
def check_multi(body: PlanCheckRequest, db: Session = Depends(get_db)):
    """Check several builds together: they compete for the same stock."""
    try:
        return check_plan(db, [(b.board_id, b.quantity) for b in body.builds]).to_dict()
    except LookupError as e:
        raise HTTPException(404, str(e))


@router.get("/orders", response_model=list[OrderOut])
def list_orders(status: str | None = None, db: Session = Depends(get_db)):
    stmt = select(Order).order_by(Order.due_date, Order.id)
    if status:
        stmt = stmt.where(Order.status == status)
    return db.scalars(stmt).all()


@router.post("/orders", response_model=OrderOut, status_code=201)
def create_order(body: OrderCreate, db: Session = Depends(get_db)):
    if db.get(Board, body.board_id) is None:
        raise HTTPException(404, f"board {body.board_id} not found")
    order = Order(board_id=body.board_id, quantity=body.quantity, due_date=body.due_date)
    db.add(order)
    db.commit()
    db.refresh(order)
    return order


def _planned_order(db: Session, order_id: int) -> Order:
    order = db.get(Order, order_id)
    if order is None:
        raise HTTPException(404, f"order {order_id} not found")
    if order.status != "planned":
        raise HTTPException(409, f"order {order_id} is {order.status}")
    return order


@router.post("/orders/{order_id}/complete", response_model=OrderOut)
def complete_order(order_id: int, db: Session = Depends(get_db)):
    """Consume the BOM from stock and record the build for forecasting. Refused (409) if any part is short."""
    order = _planned_order(db, order_id)
    result = check_build(db, order.board_id, order.quantity)
    if not result.can_build:
        short = {line.part_number: line.shortage for line in result.lines if line.shortage}
        raise HTTPException(409, {"message": "not enough stock", "shortages": short})
    for line in result.lines:
        apply_movement(db, db.get(Part, line.part_number), "consume", line.required, f"order:{order.id}")
    db.add(CompletedBuild(order_id=order.id, board_id=order.board_id, date=date.today(),
                          quantity=order.quantity))
    order.status = "completed"
    db.commit()
    return order


@router.post("/orders/{order_id}/cancel", response_model=OrderOut)
def cancel_order(order_id: int, db: Session = Depends(get_db)):
    order = _planned_order(db, order_id)
    order.status = "cancelled"
    db.commit()
    return order
