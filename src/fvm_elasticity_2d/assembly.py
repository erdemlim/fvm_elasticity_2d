"""Sparse matrix assembly for the segregated elasticity equations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .boundary import BoundaryCondition, build_boundary_map
from .fields import body_force_to_arrays, ensure_field_shape
from .material import Material
from .mesh import CartesianMesh2D

CornerName = str
ComponentName = str


_CORNER_OFFSETS: dict[CornerName, tuple[tuple[int, int], ...]] = {
    "ne": ((0, 0), (1, 0), (0, 1), (1, 1)),
    "nw": ((0, 0), (-1, 0), (0, 1), (-1, 1)),
    "se": ((0, 0), (1, 0), (0, -1), (1, -1)),
    "sw": ((0, 0), (-1, 0), (0, -1), (-1, -1)),
}


def _corner_coordinates(mesh: CartesianMesh2D, i: int, j: int, corner: CornerName) -> tuple[float, float]:
    """Return the physical coordinate of a named corner of cell ``(i, j)``."""

    if corner == "ne":
        return (i + 1) * mesh.dx, (j + 1) * mesh.dy
    if corner == "nw":
        return i * mesh.dx, (j + 1) * mesh.dy
    if corner == "se":
        return (i + 1) * mesh.dx, j * mesh.dy
    if corner == "sw":
        return i * mesh.dx, j * mesh.dy
    raise ValueError("corner must be one of 'ne', 'nw', 'se', or 'sw'.")


def _sides_at_point(mesh: CartesianMesh2D, x: float, y: float) -> list[str]:
    """Return physical boundary sides touched by a point on the domain box."""

    sides: list[str] = []
    if np.isclose(x, 0.0):
        sides.append("left")
    if np.isclose(x, mesh.lx):
        sides.append("right")
    if np.isclose(y, 0.0):
        sides.append("bottom")
    if np.isclose(y, mesh.ly):
        sides.append("top")
    return sides


def _outside_sides(mesh: CartesianMesh2D, i: int, j: int) -> list[str]:
    """Return which boundary sides an out-of-range ghost index lies beyond."""

    sides: list[str] = []
    if i < 0:
        sides.append("left")
    elif i >= mesh.nx:
        sides.append("right")
    if j < 0:
        sides.append("bottom")
    elif j >= mesh.ny:
        sides.append("top")
    return sides


def _prescribed_component_values(
    mesh: CartesianMesh2D,
    boundary_conditions: Iterable[BoundaryCondition] | None,
    component: ComponentName,
    x: float,
    y: float,
    sides: Iterable[str],
) -> list[float]:
    """Collect known displacement values imposed by fixed/symmetry boundaries."""

    bc_map = build_boundary_map(boundary_conditions)
    values: list[float] = []
    for side in sides:
        value = bc_map[side].prescribed_displacement_component(component, x, y)
        if value is not None:
            values.append(value)
    return values


def compute_corner_value(
    field: np.ndarray,
    mesh: CartesianMesh2D,
    i: int,
    j: int,
    corner: CornerName,
    component: ComponentName = "u",
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> float:
    """Return a corner value used in the explicit coupling terms.

    Internal corners are the average of the four surrounding cell-centred
    values.  Boundary corners first use any prescribed displacement value
    available at the physical corner.  If no displacement is prescribed, missing
    samples are replaced by nearest-cell extrapolation, which corresponds to the
    first-version zero-normal-gradient fallback described in the implementation
    notes.
    """

    field = ensure_field_shape(field, mesh)
    if corner not in _CORNER_OFFSETS:
        raise ValueError("corner must be one of 'ne', 'nw', 'se', or 'sw'.")
    if component not in {"u", "v"}:
        raise ValueError("component must be 'u' or 'v'.")

    x_corner, y_corner = _corner_coordinates(mesh, i, j, corner)
    boundary_sides = _sides_at_point(mesh, x_corner, y_corner)
    prescribed = _prescribed_component_values(
        mesh,
        boundary_conditions,
        component,
        x_corner,
        y_corner,
        boundary_sides,
    )
    if prescribed:
        return float(np.mean(prescribed))

    samples: list[float] = []
    for di, dj in _CORNER_OFFSETS[corner]:
        ii = i + di
        jj = j + dj
        if 0 <= ii < mesh.nx and 0 <= jj < mesh.ny:
            samples.append(float(field[jj, ii]))
            continue

        outside = _outside_sides(mesh, ii, jj)
        prescribed = _prescribed_component_values(
            mesh,
            boundary_conditions,
            component,
            x_corner,
            y_corner,
            outside,
        )
        if prescribed:
            samples.append(float(np.mean(prescribed)))
        else:
            # Nearest-cell extrapolation is the robust educational fallback for
            # traction and zero-gradient boundaries, where no displacement value
            # is available for a ghost cell.
            clamped_i = min(max(ii, 0), mesh.nx - 1)
            clamped_j = min(max(jj, 0), mesh.ny - 1)
            samples.append(float(field[clamped_j, clamped_i]))
    return float(np.mean(samples))


get_corner_value = compute_corner_value


def _internal_face_coefficient(
    mesh: CartesianMesh2D,
    material: Material,
    component: ComponentName,
    face: str,
) -> float:
    """Return the scalar diffusion coefficient for one internal face.

    The coefficient depends on which displacement component is being solved:
    the u-equation is stiffest in the x-normal direction, while the v-equation
    is stiffest in the y-normal direction.
    """

    if component == "u":
        if face in {"east", "west"}:
            return (2.0 * material.mu + material.lam) * mesh.Se / mesh.dx
        return material.mu * mesh.Sn / mesh.dy
    if component == "v":
        if face in {"east", "west"}:
            return material.mu * mesh.Se / mesh.dx
        return (2.0 * material.mu + material.lam) * mesh.Sn / mesh.dy
    raise ValueError("component must be 'u' or 'v'.")


def _boundary_face_geometry(mesh: CartesianMesh2D, side: str) -> tuple[float, float]:
    """Return ``(face_length, centre_to_boundary_distance)`` for a side."""

    if side in {"left", "right"}:
        return mesh.dy, 0.5 * mesh.dx
    if side in {"bottom", "top"}:
        return mesh.dx, 0.5 * mesh.dy
    raise ValueError(f"Unknown boundary side {side!r}.")


def _boundary_face_coefficient(
    mesh: CartesianMesh2D,
    material: Material,
    component: ComponentName,
    side: str,
) -> float:
    """Return the half-cell Dirichlet coefficient for a boundary face."""

    face_length, normal_distance = _boundary_face_geometry(mesh, side)
    if component == "u":
        stiffness = 2.0 * material.mu + material.lam if side in {"left", "right"} else material.mu
    elif component == "v":
        stiffness = material.mu if side in {"left", "right"} else 2.0 * material.mu + material.lam
    else:
        raise ValueError("component must be 'u' or 'v'.")
    return stiffness * face_length / normal_distance


def _boundary_face_center(mesh: CartesianMesh2D, i: int, j: int, side: str) -> tuple[float, float]:
    """Return the physical centre of a boundary face of cell ``(i, j)``."""

    if side == "left":
        return 0.0, (j + 0.5) * mesh.dy
    if side == "right":
        return mesh.lx, (j + 0.5) * mesh.dy
    if side == "bottom":
        return (i + 0.5) * mesh.dx, 0.0
    if side == "top":
        return (i + 0.5) * mesh.dx, mesh.ly
    raise ValueError(f"Unknown boundary side {side!r}.")


def _boundary_contribution(
    mesh: CartesianMesh2D,
    material: Material,
    bc: BoundaryCondition,
    component: ComponentName,
    i: int,
    j: int,
) -> tuple[float, float]:
    """Return ``(diagonal_addition, rhs_addition)`` for a boundary face."""

    x_face, y_face = _boundary_face_center(mesh, i, j, bc.side)
    face_length, _ = _boundary_face_geometry(mesh, bc.side)

    # Fixed values are inserted with the half-cell boundary distance.  Traction
    # is a direct force on the RHS and deliberately adds no missing-neighbour
    # stiffness.
    if bc.type == "fixed":
        prescribed = bc.prescribed_displacement_component(component, x_face, y_face)
        assert prescribed is not None
        coeff = _boundary_face_coefficient(mesh, material, component, bc.side)
        return coeff, coeff * prescribed

    if bc.type == "traction":
        tx, ty = bc.traction_at(x_face, y_face)
        return 0.0, (tx if component == "u" else ty) * face_length

    if bc.type == "symmetry_x":
        if component == "u":
            coeff = _boundary_face_coefficient(mesh, material, component, bc.side)
            return coeff, 0.0
        return 0.0, 0.0

    if bc.type == "symmetry_y":
        if component == "v":
            coeff = _boundary_face_coefficient(mesh, material, component, bc.side)
            return coeff, 0.0
        return 0.0, 0.0

    if bc.type == "zero_gradient":
        return 0.0, 0.0

    raise ValueError(f"Unsupported boundary condition type {bc.type!r}.")


def coupling_from_v(
    mesh: CartesianMesh2D,
    material: Material,
    v: np.ndarray,
    i: int,
    j: int,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> float:
    """Compute the v-derived mixed-derivative coupling for the u-equation.

    This term is evaluated explicitly in the segregated algorithm and placed on
    the right-hand side of the u solve.
    """

    v_ne = compute_corner_value(v, mesh, i, j, "ne", "v", boundary_conditions)
    v_nw = compute_corner_value(v, mesh, i, j, "nw", "v", boundary_conditions)
    v_se = compute_corner_value(v, mesh, i, j, "se", "v", boundary_conditions)
    v_sw = compute_corner_value(v, mesh, i, j, "sw", "v", boundary_conditions)

    return (
        material.lam * mesh.Se / mesh.dy * (v_ne - v_se)
        - material.lam * mesh.Sw / mesh.dy * (v_nw - v_sw)
        + material.mu * mesh.Sn / mesh.dx * (v_ne - v_nw)
        - material.mu * mesh.Ss / mesh.dx * (v_se - v_sw)
    )


def coupling_from_u(
    mesh: CartesianMesh2D,
    material: Material,
    u: np.ndarray,
    i: int,
    j: int,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> float:
    """Compute the u-derived mixed-derivative coupling for the v-equation.

    This term is evaluated from the latest u field and placed on the right-hand
    side of the v solve.
    """

    u_ne = compute_corner_value(u, mesh, i, j, "ne", "u", boundary_conditions)
    u_nw = compute_corner_value(u, mesh, i, j, "nw", "u", boundary_conditions)
    u_se = compute_corner_value(u, mesh, i, j, "se", "u", boundary_conditions)
    u_sw = compute_corner_value(u, mesh, i, j, "sw", "u", boundary_conditions)

    return (
        material.mu * mesh.Se / mesh.dy * (u_ne - u_se)
        - material.mu * mesh.Sw / mesh.dy * (u_nw - u_sw)
        + material.lam * mesh.Sn / mesh.dx * (u_ne - u_nw)
        - material.lam * mesh.Ss / mesh.dx * (u_se - u_sw)
    )


def _assemble_component_system(
    mesh: CartesianMesh2D,
    material: Material,
    coupling_field: np.ndarray,
    body_force: tuple[np.ndarray, np.ndarray] | None,
    boundary_conditions: Iterable[BoundaryCondition] | None,
    component: ComponentName,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble one scalar segregated system for either u or v.

    The matrix contains only same-component neighbour coefficients.  The
    cross-component coupling is evaluated explicitly from ``coupling_field`` and
    added to the right-hand side.
    """

    coupling_field = ensure_field_shape(coupling_field, mesh, "coupling_field")
    fx, fy = body_force_to_arrays(mesh, body_force)
    source = fx if component == "u" else fy
    bc_map = build_boundary_map(boundary_conditions)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = np.zeros(mesh.n_cells, dtype=float)

    face_specs = (
        ("east", "right", mesh.east),
        ("west", "left", mesh.west),
        ("north", "top", mesh.north),
        ("south", "bottom", mesh.south),
    )

    for j in range(mesh.ny):
        for i in range(mesh.nx):
            p = mesh.cell_id(i, j)
            if component == "u":
                rhs[p] = coupling_from_v(mesh, material, coupling_field, i, j, boundary_conditions)
            else:
                rhs[p] = coupling_from_u(mesh, material, coupling_field, i, j, boundary_conditions)
            rhs[p] += source[j, i] * mesh.volume

            diagonal = 0.0
            for face, boundary_side, neighbour_fn in face_specs:
                neighbour = neighbour_fn(i, j)
                if neighbour is not None:
                    coeff = _internal_face_coefficient(mesh, material, component, face)
                    diagonal += coeff
                    rows.append(p)
                    cols.append(neighbour)
                    data.append(-coeff)
                    continue

                diag_add, rhs_add = _boundary_contribution(
                    mesh,
                    material,
                    bc_map[boundary_side],
                    component,
                    i,
                    j,
                )
                diagonal += diag_add
                rhs[p] += rhs_add

            if diagonal != 0.0:
                rows.append(p)
                cols.append(p)
                data.append(diagonal)

    matrix = coo_matrix((data, (rows, cols)), shape=(mesh.n_cells, mesh.n_cells)).tocsr()
    return matrix, rhs


def assemble_u_system(
    mesh: CartesianMesh2D,
    material: Material,
    v: np.ndarray,
    body_force: tuple[np.ndarray, np.ndarray] | None = None,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble ``Au @ u = bu`` using the current v field for coupling."""

    return _assemble_component_system(mesh, material, v, body_force, boundary_conditions, "u")


def assemble_v_system(
    mesh: CartesianMesh2D,
    material: Material,
    u: np.ndarray,
    body_force: tuple[np.ndarray, np.ndarray] | None = None,
    boundary_conditions: Iterable[BoundaryCondition] | None = None,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble ``Av @ v = bv`` using the current u field for coupling."""

    return _assemble_component_system(mesh, material, u, body_force, boundary_conditions, "v")
