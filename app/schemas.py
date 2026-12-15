"""Pydantic request/response models for the API."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- Parts -----------------------------------------------------------------
class PartBase(ORM):
    description: str
    category: str
    value: str | None = None
    package: str | None = None
    manufacturer: str | None = None
    mpn: str | None = None
    unit_cost: float = Field(0.0, ge=0)
    lead_time_days: int = Field(14, ge=0)
    location: str | None = None


class PartCreate(PartBase):
    part_number: str = Field(min_length=1, max_length=64)
    on_hand: int = Field(0, ge=0)


class PartUpdate(ORM):
    description: str | None = None
    category: str | None = None
    value: str | None = None
    package: str | None = None
    manufacturer: str | None = None
    mpn: str | None = None
    unit_cost: float | None = Field(None, ge=0)
    lead_time_days: int | None = Field(None, ge=0)
    location: str | None = None


class PartOut(PartBase):
    part_number: str
    on_hand: int


class MovementCreate(BaseModel):
    reason: Literal["receive", "consume", "adjust"]
    quantity: int = Field(description="Positive for receive/consume; signed for adjust.")
    reference: str | None = None


class MovementOut(ORM):
    id: int
    part_number: str
    quantity: int
    reason: str
    reference: str | None
    created_at: datetime


# --- Boards / BOMs -----------------------------------------------------------
class BOMLineIn(BaseModel):
    part_number: str
    qty_per_board: int = Field(gt=0)
    refdes: str | None = None


class BOMLineOut(ORM):
    part_number: str
    qty_per_board: int
    refdes: str | None


class BoardCreate(BaseModel):
    name: str
    revision: str = "A"
    description: str | None = None
    lines: list[BOMLineIn] = []


class BoardSummary(ORM):
    id: int
    name: str
    revision: str
    description: str | None


class BoardOut(BoardSummary):
    bom_lines: list[BOMLineOut]


# --- Builds ------------------------------------------------------------------
class BuildRequest(BaseModel):
    board_id: int
    quantity: int = Field(gt=0)


class BuildCheckRequest(BuildRequest):
    include_open_orders: bool = Field(
        False, description="Reserve stock for other planned orders before checking this build."
    )


class PlanCheckRequest(BaseModel):
    builds: list[BuildRequest] = Field(min_length=1)


class ShortageLineOut(BaseModel):
    part_number: str
    description: str
    required: int
    on_hand: int
    reserved: int
    available: int
    shortage: int
    lead_time_days: int


class BuildCheckOut(BaseModel):
    can_build: bool
    max_buildable: int | None = Field(None, description="Single-board checks only.")
    total_shortage_lines: int
    longest_lead_time_days: int
    lines: list[ShortageLineOut]


class OrderCreate(BuildRequest):
    due_date: date | None = None


class OrderOut(ORM):
    id: int
    board_id: int
    quantity: int
    due_date: date | None
    status: str
    created_at: datetime


# --- Forecast / reorder ----------------------------------------------------------
class WeekValue(BaseModel):
    week: date
    quantity: float


class BoardForecastOut(BaseModel):
    board_id: int
    model: str
    history: list[WeekValue]
    forecast: list[WeekValue]


class ReorderLineOut(BaseModel):
    part_number: str
    description: str
    on_hand: int
    reserved: int
    position: int
    lead_time_days: int
    next_week_demand: float
    lead_time_demand: float
    safety_stock: float
    sigma_source: str
    abc_class: str | None
    z: float
    reorder_point: float
    order_up_to: float
    days_of_cover: float | None
    reorder_now: bool
    suggested_qty: int
    order_value: float
