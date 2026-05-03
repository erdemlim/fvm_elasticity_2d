"""Boundary-condition data structures and utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TypeAlias

VectorValue: TypeAlias = tuple[float, float]
BoundaryValue: TypeAlias = VectorValue | Callable[[float, float], VectorValue] | None

VALID_SIDES = {"left", "right", "bottom", "top"}
VALID_TYPES = {"fixed", "traction", "symmetry_x", "symmetry_y", "zero_gradient"}


@dataclass(frozen=True)
class BoundaryCondition:
    """Face boundary condition.

    ``fixed`` and ``traction`` values may be constants or callables of
    ``(x, y)``.  Callable values are useful for manufactured solutions and
    patch tests where a linear displacement is prescribed on every boundary.
    """

    side: str
    type: str
    value: BoundaryValue = None

    def __post_init__(self) -> None:
        """Normalize and validate side/type/value data at construction time."""

        side = self.side.lower()
        bc_type = self.type.lower()
        if side not in VALID_SIDES:
            raise ValueError(f"Unknown boundary side {self.side!r}.")
        if bc_type not in VALID_TYPES:
            raise ValueError(f"Unknown boundary type {self.type!r}.")
        if bc_type in {"fixed", "traction"} and self.value is None:
            raise ValueError(f"{bc_type!r} boundary conditions require a value.")
        if callable(self.value):
            value = self.value
        elif self.value is None:
            value = None
        else:
            if len(self.value) != 2:
                raise ValueError("Boundary values must contain two components.")
            value = (float(self.value[0]), float(self.value[1]))

        object.__setattr__(self, "side", side)
        object.__setattr__(self, "type", bc_type)
        object.__setattr__(self, "value", value)

    def value_at(self, x: float, y: float) -> VectorValue | None:
        """Evaluate a constant or callable boundary value at a face point."""

        if self.value is None:
            return None
        if callable(self.value):
            value = self.value(float(x), float(y))
            if len(value) != 2:
                raise ValueError("Callable boundary values must return two components.")
            return float(value[0]), float(value[1])
        return self.value

    def prescribed_displacement_component(
        self,
        component: str,
        x: float,
        y: float,
    ) -> float | None:
        """Return a prescribed displacement component, if this BC imposes one."""

        component = component.lower()
        if component not in {"u", "v"}:
            raise ValueError("component must be 'u' or 'v'.")
        if self.type == "fixed":
            value = self.value_at(x, y)
            assert value is not None
            return value[0] if component == "u" else value[1]
        if self.type == "symmetry_x" and component == "u":
            return 0.0
        if self.type == "symmetry_y" and component == "v":
            return 0.0
        return None

    def traction_at(self, x: float, y: float) -> VectorValue:
        """Return prescribed traction, or zero for non-traction conditions."""

        if self.type != "traction":
            return (0.0, 0.0)
        value = self.value_at(x, y)
        assert value is not None
        return value


def default_boundary_condition(side: str) -> BoundaryCondition:
    """Create the zero-gradient default for an unspecified boundary side."""

    return BoundaryCondition(side=side, type="zero_gradient")


def build_boundary_map(
    boundary_conditions: Iterable[BoundaryCondition] | None,
) -> dict[str, BoundaryCondition]:
    """Return one condition per side, defaulting unspecified sides to zero gradient."""

    bc_map = {side: default_boundary_condition(side) for side in VALID_SIDES}
    if boundary_conditions is None:
        return bc_map
    for bc in boundary_conditions:
        if bc.side in bc_map and bc_map[bc.side].type != "zero_gradient":
            raise ValueError(f"Duplicate boundary condition for side {bc.side!r}.")
        bc_map[bc.side] = bc
    return bc_map
