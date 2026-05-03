"""Gradient, strain, and stress postprocessing."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .boundary import BoundaryCondition, build_boundary_map
from .fields import ensure_field_shape
from .material import Material
from .mesh import CartesianMesh2D


def _boundary_component_value(
    mesh: CartesianMesh2D,
    boundary_conditions: Iterable[BoundaryCondition] | None,
    component: str,
    side: str,
    i: int,
    j: int,
) -> float | None:
    """Return a prescribed displacement component at a boundary face centre."""

    bc = build_boundary_map(boundary_conditions)[side]
    if side == "left":
        x, y = 0.0, (j + 0.5) * mesh.dy
    elif side == "right":
        x, y = mesh.lx, (j + 0.5) * mesh.dy
    elif side == "bottom":
        x, y = (i + 0.5) * mesh.dx, 0.0
    elif side == "top":
        x, y = (i + 0.5) * mesh.dx, mesh.ly
    else:
        raise ValueError(f"Unknown side {side!r}.")
    return bc.prescribed_displacement_component(component, x, y)


def _component_gradients(
    mesh: CartesianMesh2D,
    field: np.ndarray,
    component: str,
    boundary_conditions: Iterable[BoundaryCondition] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one displacement component's x/y gradients at cell centres.

    Interior cells use central differences.  Boundary cells use prescribed
    displacement values when available; otherwise they fall back to one-sided
    differences from neighbouring cell centres.
    """

    field = ensure_field_shape(field, mesh, component)
    d_dx = np.zeros(mesh.shape, dtype=float)
    d_dy = np.zeros(mesh.shape, dtype=float)

    for j in range(mesh.ny):
        for i in range(mesh.nx):
            if mesh.nx == 1:
                left = _boundary_component_value(mesh, boundary_conditions, component, "left", i, j)
                right = _boundary_component_value(mesh, boundary_conditions, component, "right", i, j)
                if left is not None and right is not None:
                    d_dx[j, i] = (right - left) / mesh.lx
                elif left is not None:
                    d_dx[j, i] = (field[j, i] - left) / (0.5 * mesh.dx)
                elif right is not None:
                    d_dx[j, i] = (right - field[j, i]) / (0.5 * mesh.dx)
            elif 0 < i < mesh.nx - 1:
                d_dx[j, i] = (field[j, i + 1] - field[j, i - 1]) / (2.0 * mesh.dx)
            elif i == 0:
                left = _boundary_component_value(mesh, boundary_conditions, component, "left", i, j)
                if left is not None:
                    d_dx[j, i] = (field[j, i] - left) / (0.5 * mesh.dx)
                else:
                    d_dx[j, i] = (field[j, i + 1] - field[j, i]) / mesh.dx
            else:
                right = _boundary_component_value(mesh, boundary_conditions, component, "right", i, j)
                if right is not None:
                    d_dx[j, i] = (right - field[j, i]) / (0.5 * mesh.dx)
                else:
                    d_dx[j, i] = (field[j, i] - field[j, i - 1]) / mesh.dx

            if mesh.ny == 1:
                bottom = _boundary_component_value(mesh, boundary_conditions, component, "bottom", i, j)
                top = _boundary_component_value(mesh, boundary_conditions, component, "top", i, j)
                if bottom is not None and top is not None:
                    d_dy[j, i] = (top - bottom) / mesh.ly
                elif bottom is not None:
                    d_dy[j, i] = (field[j, i] - bottom) / (0.5 * mesh.dy)
                elif top is not None:
                    d_dy[j, i] = (top - field[j, i]) / (0.5 * mesh.dy)
            elif 0 < j < mesh.ny - 1:
                d_dy[j, i] = (field[j + 1, i] - field[j - 1, i]) / (2.0 * mesh.dy)
            elif j == 0:
                bottom = _boundary_component_value(mesh, boundary_conditions, component, "bottom", i, j)
                if bottom is not None:
                    d_dy[j, i] = (field[j, i] - bottom) / (0.5 * mesh.dy)
                else:
                    d_dy[j, i] = (field[j + 1, i] - field[j, i]) / mesh.dy
            else:
                top = _boundary_component_value(mesh, boundary_conditions, component, "top", i, j)
                if top is not None:
                    d_dy[j, i] = (top - field[j, i]) / (0.5 * mesh.dy)
                else:
                    d_dy[j, i] = (field[j, i] - field[j - 1, i]) / mesh.dy

    return d_dx, d_dy


def compute_cell_gradients(
    mesh: CartesianMesh2D,
    u: np.ndarray,
    v: np.ndarray,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> dict[str, np.ndarray]:
    """Compute all four displacement gradients at cell centres."""

    du_dx, du_dy = _component_gradients(mesh, u, "u", boundary_conditions)
    dv_dx, dv_dy = _component_gradients(mesh, v, "v", boundary_conditions)
    return {
        "du_dx": du_dx,
        "du_dy": du_dy,
        "dv_dx": dv_dx,
        "dv_dy": dv_dy,
    }


def compute_strain_stress(
    mesh: CartesianMesh2D,
    material: Material,
    u: np.ndarray,
    v: np.ndarray,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> dict[str, np.ndarray]:
    """Compute small strain, plane-strain stress, and von Mises fields."""

    gradients = compute_cell_gradients(mesh, u, v, boundary_conditions)
    du_dx = gradients["du_dx"]
    du_dy = gradients["du_dy"]
    dv_dx = gradients["dv_dx"]
    dv_dy = gradients["dv_dy"]

    strain_xx = du_dx
    strain_yy = dv_dy
    strain_xy = 0.5 * (du_dy + dv_dx)

    sigma_xx = (2.0 * material.mu + material.lam) * strain_xx + material.lam * strain_yy
    sigma_yy = material.lam * strain_xx + (2.0 * material.mu + material.lam) * strain_yy
    sigma_xy = 2.0 * material.mu * strain_xy
    sigma_zz = material.lam * (strain_xx + strain_yy)
    sigma_vm = np.sqrt(
        0.5
        * (
            (sigma_xx - sigma_yy) ** 2
            + (sigma_yy - sigma_zz) ** 2
            + (sigma_zz - sigma_xx) ** 2
        )
        + 3.0 * sigma_xy**2
    )

    return {
        **gradients,
        "strain_xx": strain_xx,
        "strain_yy": strain_yy,
        "strain_xy": strain_xy,
        "sigma_xx": sigma_xx,
        "sigma_yy": sigma_yy,
        "sigma_xy": sigma_xy,
        "sigma_zz": sigma_zz,
        "sigma_vm": sigma_vm,
    }
