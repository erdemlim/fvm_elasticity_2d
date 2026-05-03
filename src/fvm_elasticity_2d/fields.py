"""Field storage and conversion helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .mesh import CartesianMesh2D


def zeros(mesh: CartesianMesh2D) -> np.ndarray:
    """Create a zero-valued cell-centred scalar field."""

    return np.zeros(mesh.shape, dtype=float)


def ensure_field_shape(field: np.ndarray, mesh: CartesianMesh2D, name: str = "field") -> np.ndarray:
    """Convert input to a float array and verify ``(ny, nx)`` shape."""

    array = np.asarray(field, dtype=float)
    if array.shape != mesh.shape:
        raise ValueError(f"{name} must have shape {mesh.shape}, got {array.shape}.")
    return array


def field_to_vector(field: np.ndarray) -> np.ndarray:
    """Flatten a ``(ny, nx)`` field using row-major cell ordering."""

    return np.asarray(field, dtype=float).reshape(-1)


def vector_to_field(vector: np.ndarray, mesh: CartesianMesh2D) -> np.ndarray:
    """Convert a row-major vector back to a ``(ny, nx)`` field."""

    array = np.asarray(vector, dtype=float)
    if array.size != mesh.n_cells:
        raise ValueError(f"Vector must contain {mesh.n_cells} entries, got {array.size}.")
    return array.reshape(mesh.shape)


def _source_to_field(source: float | np.ndarray, mesh: CartesianMesh2D, name: str) -> np.ndarray:
    """Convert a scalar or array source component into a field array."""

    if np.isscalar(source):
        return np.full(mesh.shape, float(source), dtype=float)
    return ensure_field_shape(np.asarray(source, dtype=float), mesh, name)


def body_force_to_arrays(
    mesh: CartesianMesh2D,
    body_force: tuple[float | np.ndarray, float | np.ndarray]
    | Callable[[float, float], tuple[float, float]]
    | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a body-force specification into ``fx`` and ``fy`` arrays.

    Body force components are force per unit volume and are stored at cell
    centres with shape ``(ny, nx)``.
    """

    if body_force is None:
        return zeros(mesh), zeros(mesh)

    if callable(body_force):
        fx = zeros(mesh)
        fy = zeros(mesh)
        for j in range(mesh.ny):
            for i in range(mesh.nx):
                x, y = mesh.cell_center(i, j)
                value = body_force(x, y)
                if len(value) != 2:
                    raise ValueError("Callable body_force must return two components.")
                fx[j, i] = float(value[0])
                fy[j, i] = float(value[1])
        return fx, fy

    if len(body_force) != 2:
        raise ValueError("body_force must contain two components.")
    return (
        _source_to_field(body_force[0], mesh, "fx"),
        _source_to_field(body_force[1], mesh, "fy"),
    )
