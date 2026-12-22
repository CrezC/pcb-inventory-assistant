"""ORM tables: Part, Board + BOMLine, StockMovement, Order."""
import datetime as dt
from datetime import date, datetime

from sqlalchemy import Date, DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class Part(Base):
    __tablename__ = "parts"

    part_number: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(32), index=True)
    value: Mapped[str | None] = mapped_column(String(32))
    package: Mapped[str | None] = mapped_column(String(32))
    manufacturer: Mapped[str | None] = mapped_column(String(64))
    mpn: Mapped[str | None] = mapped_column(String(64), index=True)
    unit_cost: Mapped[float] = mapped_column(default=0.0)
    lead_time_days: Mapped[int] = mapped_column(default=14)
    location: Mapped[str | None] = mapped_column(String(32))
    # Kept in step with StockMovement rows by app.services.stock.apply_movement.
    on_hand: Mapped[int] = mapped_column(Integer, default=0)

    movements: Mapped[list["StockMovement"]] = relationship(back_populates="part")


class Board(Base):
    """A board revision. One BOM per (name, revision)."""

    __tablename__ = "boards"
    __table_args__ = (UniqueConstraint("name", "revision"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    revision: Mapped[str] = mapped_column(String(16), default="A")
    description: Mapped[str | None] = mapped_column(String(255))

    bom_lines: Mapped[list["BOMLine"]] = relationship(
        back_populates="board", cascade="all, delete-orphan", order_by="BOMLine.id"
    )


class BOMLine(Base):
    __tablename__ = "bom_lines"
    __table_args__ = (UniqueConstraint("board_id", "part_number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    board_id: Mapped[int] = mapped_column(ForeignKey("boards.id", ondelete="CASCADE"))
    part_number: Mapped[str] = mapped_column(ForeignKey("parts.part_number"))
    qty_per_board: Mapped[int] = mapped_column(Integer)
    refdes: Mapped[str | None] = mapped_column(String(255))

    board: Mapped[Board] = relationship(back_populates="bom_lines")
    part: Mapped[Part] = relationship()


class StockMovement(Base):
    """Signed stock change: +receive, -consume, +/-adjust."""

    __tablename__ = "stock_movements"

    id: Mapped[int] = mapped_column(primary_key=True)
    part_number: Mapped[str] = mapped_column(ForeignKey("parts.part_number"), index=True)
    quantity: Mapped[int] = mapped_column(Integer)
    reason: Mapped[str] = mapped_column(String(16))
    reference: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    part: Mapped[Part] = relationship(back_populates="movements")


class BuildHistory(Base):
    """Imported history: boards built per day, one row for every day (0 = nothing built).

    Builds completed in the app go to CompletedBuild; forecasting joins the two.
    """

    __tablename__ = "build_history"
    __table_args__ = (UniqueConstraint("board_id", "date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    board_id: Mapped[int] = mapped_column(ForeignKey("boards.id", ondelete="CASCADE"), index=True)
    date: Mapped[dt.date] = mapped_column(Date, index=True)
    quantity: Mapped[int] = mapped_column(Integer)


class Order(Base):
    """A build order: make `quantity` of a board by `due_date`."""

    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(primary_key=True)
    board_id: Mapped[int] = mapped_column(ForeignKey("boards.id"))
    quantity: Mapped[int] = mapped_column(Integer)
    due_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[str] = mapped_column(String(16), default="planned")  # planned | completed | cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    board: Mapped[Board] = relationship()


class CompletedBuild(Base):
    """One completed build order: the demand signal recorded by the app itself."""

    __tablename__ = "completed_builds"

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), unique=True)
    board_id: Mapped[int] = mapped_column(ForeignKey("boards.id", ondelete="CASCADE"), index=True)
    date: Mapped[dt.date] = mapped_column(Date, index=True)
    quantity: Mapped[int] = mapped_column(Integer)
