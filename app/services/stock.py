"""Stock movements: the only place on_hand changes."""
from sqlalchemy.orm import Session

from app.models import Part, StockMovement


class InsufficientStock(ValueError):
    pass


def signed_quantity(reason: str, quantity: int) -> int:
    if reason in ("receive", "consume") and quantity <= 0:
        raise ValueError(f"{reason} quantity must be positive")
    if reason == "adjust" and quantity == 0:
        raise ValueError("adjust quantity must be non-zero")
    return -quantity if reason == "consume" else quantity


def apply_movement(db: Session, part: Part, reason: str, quantity: int,
                   reference: str | None = None) -> StockMovement:
    """Record a movement and update on_hand. Caller commits."""
    delta = signed_quantity(reason, quantity)
    if part.on_hand + delta < 0:
        raise InsufficientStock(
            f"{part.part_number}: on_hand {part.on_hand}, cannot apply {delta}"
        )
    part.on_hand += delta
    mv = StockMovement(part_number=part.part_number, quantity=delta, reason=reason, reference=reference)
    db.add(mv)
    return mv
