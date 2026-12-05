"""Quantity states that preserve unknowns without false zero values."""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Self

from pydantic import Field, model_validator

from datamodel.schemas.inventory.common import LCISchemaModel, StableId


class QuantityStatus(str, Enum):
    POINT = "point"
    RANGE = "range"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "not_applicable"


class QuantityState(LCISchemaModel):
    """A single always-valid quantity representation.

    Direction is represented by LCI relations, so numeric quantities are
    non-negative. ``unknown`` has no numeric slot and therefore cannot encode
    either a fabricated point or the sentinel value zero.
    """

    state: QuantityStatus
    value: Decimal | None = Field(default=None, ge=0)
    minimum: Decimal | None = Field(default=None, ge=0)
    maximum: Decimal | None = Field(default=None, ge=0)
    unit: str | None = None
    note: str | None = None
    derivation_evidence_id: StableId | None = None

    @model_validator(mode="after")
    def _coherent_state(self) -> Self:
        numeric = (self.value, self.minimum, self.maximum)
        if self.state == QuantityStatus.POINT:
            if self.value is None or self.minimum is not None or self.maximum is not None:
                raise ValueError("point quantity requires value and forbids range bounds")
            if not self.unit:
                raise ValueError("point quantity requires unit")
        elif self.state == QuantityStatus.RANGE:
            if self.value is not None or self.minimum is None or self.maximum is None:
                raise ValueError("range quantity requires minimum and maximum only")
            if self.minimum > self.maximum:
                raise ValueError("quantity minimum must be <= maximum")
            if not self.unit:
                raise ValueError("range quantity requires unit")
        elif self.state == QuantityStatus.UNKNOWN:
            if any(item is not None for item in numeric):
                raise ValueError("unknown quantity must not contain numeric values, including zero")
            # The authoritative explanation lives in the linked E unknown/data-gap
            # record. ForegroundLCIAnswer validation enforces that link; duplicating
            # the statement here creates two independently maintained authorities.
        else:
            if any(item is not None for item in numeric) or self.unit is not None:
                raise ValueError("not_applicable quantity must not contain a value or unit")
            if not self.note:
                raise ValueError("not_applicable quantity requires an explicit note")
        return self


__all__ = ["QuantityState", "QuantityStatus"]
