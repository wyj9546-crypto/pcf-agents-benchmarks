"""Input contract and explicit unit dimensions for Mapping proxy v1.

This module does not infer an inventory quantity, technology, region or basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping


def _terms(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(t.strip().casefold() for t in value if isinstance(t, str) and t.strip())


# (canonical display, physical dimension, amount in the dimension's base unit).
# Base units: kg, MJ, m3, m2, m, hour, tonne-km and passenger-km respectively.
_UNITS: dict[str, tuple[str, str, float]] = {
    '件': ('unit', 'item', 1.0), '个': ('unit', 'item', 1.0), 'piece': ('unit', 'item', 1.0),
    '码': ('yard', 'length', 0.9144), 'yard': ('yard', 'length', 0.9144), 'yd': ('yard','length',0.9144),
    '条': ('unit','item',1.0), '张': ('unit','item',1.0), '片': ('unit','item',1.0), 'pcs': ('unit','item',1.0),
    '米': ('m', 'length', 1.0), '平方米': ('m2', 'area', 1.0), '立方米': ('m3', 'volume', 1.0),
    'kg': ('kg', 'mass', 1.0), 'kilogram': ('kg', 'mass', 1.0),
    'g': ('g', 'mass', 0.001), 'gram': ('g', 'mass', 0.001),
    'mg': ('mg', 'mass', 0.000001),
    't': ('t', 'mass', 1000.0), 'tonne': ('t', 'mass', 1000.0),
    'metric ton': ('t', 'mass', 1000.0), 'metric tonne': ('t', 'mass', 1000.0),
    'mj': ('MJ', 'energy', 1.0), 'kj': ('kJ', 'energy', 0.001),
    'gj': ('GJ', 'energy', 1000.0), 'kwh': ('kWh', 'energy', 3.6),
    'wh': ('Wh', 'energy', 0.0036), 'mwh': ('MWh', 'energy', 3600.0),
    'm3': ('m3', 'volume', 1.0), 'm³': ('m3', 'volume', 1.0),
    'l': ('l', 'volume', 0.001), 'liter': ('l', 'volume', 0.001),
    'litre': ('l', 'volume', 0.001),
    'm2': ('m2', 'area', 1.0), 'm²': ('m2', 'area', 1.0),
    'ha': ('ha', 'area', 10000.0), 'm': ('m', 'length', 1.0),
    'km': ('km', 'length', 1000.0), 'hour': ('hour', 'time', 1.0),
    'h': ('hour', 'time', 1.0), 'unit': ('unit', 'item', 1.0),
    'item': ('unit', 'item', 1.0),
    'metric ton*km': ('metric ton*km', 'mass_distance', 1.0),
    'tkm': ('metric ton*km', 'mass_distance', 1.0),
    'person*km': ('person*km', 'person_distance', 1.0),
    'm*year': ('m*year', 'length_time', 1.0),
    'm2*year': ('m2*year', 'area_time', 1.0),
    'kg*day': ('kg*day', 'mass_time', 1.0),
    'km*year': ('km*year', 'length_time', 1000.0),
    'guest night': ('guest night', 'guest_night', 1.0),
}

_CATEGORIES = frozenset({'electricity', 'fuels_heat', 'materials',
                         'electricity_intensive', 'transport'})
_ROLES = frozenset({'purchased', 'own_process', 'unknown'})


def unit_info(unit: str | None) -> tuple[str, str, float] | None:
    """Return an explicit conversion; an unrecognised unit remains unknown."""
    key = re.sub(r'\s+', ' ', str(unit or '').strip().casefold())
    return _UNITS.get(key)


@dataclass(frozen=True)
class Basis:
    type: str | None = None
    concentration: float | None = None
    known: bool = False


@dataclass(frozen=True)
class RequirementCard:
    item_id: str
    name_raw: str
    name_en: str
    category: str
    unit: str
    unit_dim: str | None
    basis: Basis
    role_hint: str = 'unknown'
    geography: str | None = None
    year: int | None = None
    tech_hint: str | None = None
    unknown_fields: tuple[str, ...] = field(default_factory=tuple)
    # Optional explicit code; it is never guessed from a retrieved candidate.
    isic4: str | None = None
    # Optional hard constraints taken from the public requirement text (empty = no gate).
    identity_terms: tuple[str, ...] = field(default_factory=tuple)
    required_route_terms: tuple[str, ...] = field(default_factory=tuple)
    excluded_route_terms: tuple[str, ...] = field(default_factory=tuple)
    supply_role: str | None = None  # 'market' | 'production' | None
    # v2.2 (opt-in): closest substitutes named from the public text, used only when the substance has no record.
    proxy_terms: tuple[str, ...] = field(default_factory=tuple)
    proxy_fallback: bool = False
    catalogue_mapping: bool = False
    inventory_dimension: str | None = None
    task_mode: str = 'unspecified'
    original_question: str = ''
    # Public-text family/function clues are ranking evidence, never an eligibility list.
    material_function_terms: tuple[str, ...] = field(default_factory=tuple)
    core_entity_terms: tuple[str, ...] = field(default_factory=tuple)
    parent_system_terms: tuple[str, ...] = field(default_factory=tuple)
    generic_proxy_terms: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> 'RequirementCard':
        basis_value = value.get('basis') or {}
        if isinstance(basis_value, Basis):
            basis = basis_value
        elif isinstance(basis_value, Mapping):
            basis = Basis(type=basis_value.get('type'),
                          concentration=basis_value.get('concentration'),
                          known=basis_value.get('known', False))
        else:
            raise ValueError('basis must be an object')
        unknown = value.get('unknown_fields') or ()
        if isinstance(unknown, str) or not isinstance(unknown, (list, tuple)):
            raise ValueError('unknown_fields must be an array')
        return cls(item_id=str(value.get('item_id') or ''),
                   name_raw=str(value.get('name_raw') or ''),
                   name_en=str(value.get('name_en') or ''),
                   category=str(value.get('category') or ''),
                   unit=str(value.get('unit') or ''),
                   unit_dim=value.get('unit_dim'), basis=basis,
                   role_hint=str(value.get('role_hint') or 'unknown'),
                   geography=value.get('geography'), year=value.get('year'),
                   tech_hint=value.get('tech_hint'), unknown_fields=tuple(unknown),
                   isic4=(str(value.get('isic4')).strip() if value.get('isic4') is not None else None),
                   identity_terms=_terms(value.get('identity_terms')),
                   required_route_terms=_terms(value.get('required_route_terms')),
                   excluded_route_terms=_terms(value.get('excluded_route_terms')),
                   supply_role=value.get('supply_role') if value.get('supply_role') in ('market', 'production') else None,
                   proxy_terms=_terms(value.get('proxy_terms')),
                   proxy_fallback=value.get('proxy_fallback') is True,
                   catalogue_mapping=value.get('catalogue_mapping') is True,
                   inventory_dimension=value.get('inventory_dimension'), task_mode=value.get('task_mode','unspecified'),
                   original_question=str(value.get('original_question') or value.get('name_raw') or ''),
                   material_function_terms=_terms(value.get('material_function_terms')),
                   core_entity_terms=_terms(value.get('core_entity_terms')),
                   parent_system_terms=_terms(value.get('parent_system_terms')),
                   generic_proxy_terms=_terms(value.get('generic_proxy_terms')))

    def validate(self) -> dict[str, Any]:
        missing = [name for name in ('name_en', 'unit')
                   if not str(getattr(self, name) or '').strip()]
        invalid: list[str] = []
        info = unit_info(self.unit)
        if self.unit and info is None:
            invalid.append('unsupported_unit')
        if info and self.unit_dim and self.unit_dim != info[1]:
            invalid.append('unit_dim_mismatch')
        if self.category not in _CATEGORIES:
            invalid.append('category')
        if self.role_hint not in _ROLES:
            invalid.append('role_hint')
        if not isinstance(self.basis.known, bool):
            invalid.append('basis.known')
        if self.basis.known and not self.basis.type:
            invalid.append('basis_known_missing_type')
        if self.basis.concentration is not None:
            try:
                concentration = float(self.basis.concentration)
                if (isinstance(self.basis.concentration, bool) or not math.isfinite(concentration)
                        or not 0 < concentration <= 1):
                    invalid.append('basis.concentration')
            except (TypeError, ValueError):
                invalid.append('basis.concentration')
        if self.year is not None and (isinstance(self.year, bool) or not isinstance(self.year, int)
                                      or not 1 <= self.year <= 9999):
            invalid.append('year')
        if self.isic4 not in (None, '') and (not isinstance(self.isic4, str) or not re.fullmatch(r'\d{4}', self.isic4)):
            invalid.append('isic4')
        status = 'requirement_unclear' if missing else 'invalid' if invalid else 'valid'
        return {'status': status, 'message': '需求不明' if missing else None,
                'missing': missing, 'invalid': invalid,
                'unit_dim': info[1] if info else None, 'unit_to_base': info[2] if info else None}
