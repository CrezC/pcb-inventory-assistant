from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db import get_db
from app.models import Board, BOMLine, Part
from app.schemas import BoardCreate, BoardOut, BoardSummary, BOMLineIn

router = APIRouter(prefix="/boards", tags=["boards & BOMs"])


def _validate_lines(db: Session, lines: list[BOMLineIn]) -> None:
    pns = [line.part_number for line in lines]
    if len(pns) != len(set(pns)):
        raise HTTPException(422, "duplicate part_number in BOM; combine the lines")
    known = set(db.scalars(select(Part.part_number).where(Part.part_number.in_(pns))))
    missing = sorted(set(pns) - known)
    if missing:
        raise HTTPException(422, f"unknown part numbers: {missing}")


def _get_board(db: Session, board_id: int) -> Board:
    board = db.scalar(select(Board).options(selectinload(Board.bom_lines)).where(Board.id == board_id))
    if board is None:
        raise HTTPException(404, f"board {board_id} not found")
    return board


@router.get("", response_model=list[BoardSummary])
def list_boards(db: Session = Depends(get_db)):
    return db.scalars(select(Board).order_by(Board.name, Board.revision)).all()


@router.get("/{board_id}", response_model=BoardOut)
def get_board(board_id: int, db: Session = Depends(get_db)):
    return _get_board(db, board_id)


@router.post("", response_model=BoardOut, status_code=201)
def create_board(body: BoardCreate, db: Session = Depends(get_db)):
    if db.scalar(select(Board).where(Board.name == body.name, Board.revision == body.revision)):
        raise HTTPException(409, f"{body.name} rev {body.revision} already exists")
    _validate_lines(db, body.lines)
    board = Board(name=body.name, revision=body.revision, description=body.description,
                  bom_lines=[BOMLine(**line.model_dump()) for line in body.lines])
    db.add(board)
    db.commit()
    return _get_board(db, board.id)


@router.put("/{board_id}/lines", response_model=BoardOut)
def replace_bom(board_id: int, lines: list[BOMLineIn], db: Session = Depends(get_db)):
    """Replace the whole BOM. For a real design change, create a new revision instead."""
    board = _get_board(db, board_id)
    _validate_lines(db, lines)
    board.bom_lines.clear()
    db.flush()
    board.bom_lines.extend(BOMLine(**line.model_dump()) for line in lines)
    db.commit()
    db.expire_all()
    return _get_board(db, board_id)
