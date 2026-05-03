"""Structured Cartesian mesh for cell-centred finite volumes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CartesianMesh2D:
    """Uniform 2D Cartesian mesh with row-major cell numbering.

    Field arrays are stored with shape ``(ny, nx)`` and indexed as
    ``field[j, i]``.  Cell ids use ``p = j * nx + i``.
    """

    nx: int
    ny: int
    lx: float
    ly: float
    dx: float = field(init=False)
    dy: float = field(init=False)
    volume: float = field(init=False)
    Se: float = field(init=False)
    Sw: float = field(init=False)
    Sn: float = field(init=False)
    Ss: float = field(init=False)

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("nx and ny must be positive.")
        if self.lx <= 0.0 or self.ly <= 0.0:
            raise ValueError("lx and ly must be positive.")

        dx = self.lx / self.nx
        dy = self.ly / self.ny
        object.__setattr__(self, "dx", dx)
        object.__setattr__(self, "dy", dy)
        object.__setattr__(self, "volume", dx * dy)
        object.__setattr__(self, "Se", dy)
        object.__setattr__(self, "Sw", dy)
        object.__setattr__(self, "Sn", dx)
        object.__setattr__(self, "Ss", dx)

    @property
    def n_cells(self) -> int:
        """Total number of finite-volume cells."""

        return self.nx * self.ny

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape used for cell-centred fields: ``(ny, nx)``."""

        return (self.ny, self.nx)

    def validate_indices(self, i: int, j: int) -> None:
        """Raise an error if a structured cell index is outside the mesh."""

        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise IndexError(f"Cell index ({i}, {j}) is outside the mesh.")

    def cell_id(self, i: int, j: int) -> int:
        """Map structured indices ``(i, j)`` to row-major cell id ``p``."""

        self.validate_indices(i, j)
        return j * self.nx + i

    def ij_from_cell_id(self, p: int) -> tuple[int, int]:
        """Map row-major cell id ``p`` back to structured indices."""

        if not (0 <= p < self.n_cells):
            raise IndexError(f"Cell id {p} is outside the mesh.")
        j, i = divmod(p, self.nx)
        return i, j

    def cell_center(self, i: int, j: int) -> tuple[float, float]:
        """Return the physical coordinates of one cell centre."""

        self.validate_indices(i, j)
        return (i + 0.5) * self.dx, (j + 0.5) * self.dy

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``x`` and ``y`` coordinate arrays with shape ``(ny, nx)``."""

        x = (np.arange(self.nx) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dy
        return np.meshgrid(x, y)

    def east(self, i: int, j: int) -> int | None:
        """Return the east-neighbour cell id, or ``None`` on a boundary."""

        self.validate_indices(i, j)
        return None if i == self.nx - 1 else self.cell_id(i + 1, j)

    def west(self, i: int, j: int) -> int | None:
        """Return the west-neighbour cell id, or ``None`` on a boundary."""

        self.validate_indices(i, j)
        return None if i == 0 else self.cell_id(i - 1, j)

    def north(self, i: int, j: int) -> int | None:
        """Return the north-neighbour cell id, or ``None`` on a boundary."""

        self.validate_indices(i, j)
        return None if j == self.ny - 1 else self.cell_id(i, j + 1)

    def south(self, i: int, j: int) -> int | None:
        """Return the south-neighbour cell id, or ``None`` on a boundary."""

        self.validate_indices(i, j)
        return None if j == 0 else self.cell_id(i, j - 1)

    def is_east_boundary(self, i: int, j: int) -> bool:
        """Return ``True`` if a cell touches the east boundary."""

        self.validate_indices(i, j)
        return i == self.nx - 1

    def is_west_boundary(self, i: int, j: int) -> bool:
        """Return ``True`` if a cell touches the west boundary."""

        self.validate_indices(i, j)
        return i == 0

    def is_north_boundary(self, i: int, j: int) -> bool:
        """Return ``True`` if a cell touches the north boundary."""

        self.validate_indices(i, j)
        return j == self.ny - 1

    def is_south_boundary(self, i: int, j: int) -> bool:
        """Return ``True`` if a cell touches the south boundary."""

        self.validate_indices(i, j)
        return j == 0
