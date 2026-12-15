from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Part, StockMovement
from app.schemas import MovementCreate, MovementOut, PartCreate, PartOut, PartUpdate
from app.services.stock import InsufficientStock, apply_movement

router = APIRouter(prefix="/parts", tags=["parts"])


def get_part_or_404(db: Session, part_number: str) -> Part:
    part = db.get(Part, part_number)
    if part is None:
        raise HTTPException(404, f"part {part_number} not found")
    return part


@router.get("", response_model=list[PartOut])
def list_parts(category: str | None = None,
               q: str | None = Query(None, description="Substring of part #, MPN or description"),
               low_stock_below: int | None = Query(None, ge=0),
               limit: int = Query(200, le=1000), offset: int = 0,
               db: Session = Depends(get_db)):
    stmt = select(Part).order_by(Part.part_number)
    if category:
        stmt = stmt.where(Part.category == category)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Part.part_number.ilike(like), Part.mpn.ilike(like), Part.description.ilike(like)))
    if low_stock_below is not None:
        stmt = stmt.where(Part.on_hand < low_stock_below)
    return db.scalars(stmt.limit(limit).offset(offset)).all()


@router.get("/{part_number}", response_model=PartOut)
def get_part(part_number: str, db: Session = Depends(get_db)):
    return get_part_or_404(db, part_number)


@router.post("", response_model=PartOut, status_code=201)
def create_part(body: PartCreate, db: Session = Depends(get_db)):
    if db.get(Part, body.part_number):
        raise HTTPException(409, f"part {body.part_number} already exists")
    data = body.model_dump()
    on_hand = data.pop("on_hand")
    part = Part(**data, on_hand=0)
    db.add(part)
    if on_hand:
        apply_movement(db, part, "adjust", on_hand, "initial-count")
    db.commit()
    return part


@router.patch("/{part_number}", response_model=PartOut)
def update_part(part_number: str, body: PartUpdate, db: Session = Depends(get_db)):
    part = get_part_or_404(db, part_number)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(part, k, v)
    db.commit()
    return part


@router.post("/{part_number}/movements", response_model=MovementOut, status_code=201)
def add_movement(part_number: str, body: MovementCreate, db: Session = Depends(get_db)):
    part = get_part_or_404(db, part_number)
    try:
        mv = apply_movement(db, part, body.reason, body.quantity, body.reference)
    except InsufficientStock as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    db.commit()
    db.refresh(mv)
    return mv


@router.get("/{part_number}/movements", response_model=list[MovementOut])
def list_movements(part_number: str, db: Session = Depends(get_db)):
    get_part_or_404(db, part_number)
    stmt = (select(StockMovement).where(StockMovement.part_number == part_number)
            .order_by(StockMovement.created_at.desc(), StockMovement.id.desc()))
    return db.scalars(stmt).all()
