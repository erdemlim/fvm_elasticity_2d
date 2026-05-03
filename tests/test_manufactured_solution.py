import math

import numpy as np

from fvm_elasticity_2d import (
    BoundaryCondition,
    CartesianMesh2D,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
)


E = 1.0e5
NU = 0.3
A = 1.0e-3
B = -0.7e-3


def exact_quadratic(x, y):
    return A * x**2 * y, B * x * y**2


def exact_quadratic_bcs() -> list[BoundaryCondition]:
    return [
        BoundaryCondition("left", "fixed", exact_quadratic),
        BoundaryCondition("right", "fixed", exact_quadratic),
        BoundaryCondition("bottom", "fixed", exact_quadratic),
        BoundaryCondition("top", "fixed", exact_quadratic),
    ]


def manufactured_body_force(material: Material):
    mu = material.mu
    lam = material.lam

    def body_force(x: float, y: float) -> tuple[float, float]:
        fx = -2.0 * y * ((2.0 * mu + lam) * A + (lam + mu) * B)
        fy = -2.0 * x * ((lam + mu) * A + (2.0 * mu + lam) * B)
        return fx, fy

    return body_force


def l2_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray) -> float:
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_quadratic(x, y)
    error_squared = (u - u_exact) ** 2 + (v - v_exact) ** 2
    return float(math.sqrt(np.sum(mesh.volume * error_squared) / np.sum(np.full(mesh.shape, mesh.volume))))


def solve_quadratic_mms(N: int):
    mesh = CartesianMesh2D(nx=N, ny=N, lx=1.0, ly=1.0)
    material = Material(E=E, nu=NU)
    options = SolverOptions(
        max_outer_iterations=500,
        tolerance=1.0e-9,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
    )
    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        exact_quadratic_bcs(),
        body_force=manufactured_body_force(material),
        options=options,
    ).solve()
    return mesh, result, l2_error(mesh, result.u, result.v)


def test_quadratic_manufactured_solution_converges_second_order() -> None:
    results = [solve_quadratic_mms(N) for N in (8, 16, 32)]
    errors = [error for _, _, error in results]

    for _, result, _ in results:
        assert result.converged

    assert errors[1] < errors[0]
    assert errors[2] < errors[1]

    order_8_to_16 = math.log(errors[0] / errors[1]) / math.log(2.0)
    order_16_to_32 = math.log(errors[1] / errors[2]) / math.log(2.0)

    assert order_8_to_16 > 1.8
    assert order_16_to_32 > 1.8


def test_linear_patch_near_machine_precision() -> None:
    mesh = CartesianMesh2D(nx=8, ny=8, lx=1.0, ly=1.0)
    material = Material(E=E, nu=NU)
    a1, a2 = 1.0e-3, -2.0e-4
    b1, b2 = 3.0e-4, -4.0e-4

    def exact_linear(x, y):
        return a1 * x + a2 * y, b1 * x + b2 * y

    bcs = [
        BoundaryCondition("left", "fixed", exact_linear),
        BoundaryCondition("right", "fixed", exact_linear),
        BoundaryCondition("bottom", "fixed", exact_linear),
        BoundaryCondition("top", "fixed", exact_linear),
    ]
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-11,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
    )
    result = SegregatedElasticitySolver2D(mesh, material, bcs, options=options).solve()
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_linear(x, y)

    assert result.converged
    assert np.max(np.abs(result.u - u_exact)) < 1.0e-10
    assert np.max(np.abs(result.v - v_exact)) < 1.0e-10
