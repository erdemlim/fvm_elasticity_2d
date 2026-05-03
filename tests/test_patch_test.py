import numpy as np

from fvm_elasticity_2d import (
    BoundaryCondition,
    CartesianMesh2D,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
)


def test_linear_patch_test_reproduces_displacements_and_constant_stress() -> None:
    mesh = CartesianMesh2D(nx=8, ny=5, lx=2.0, ly=1.0)
    material = Material(E=100.0, nu=0.25)
    a, b, c, d = 1.0e-3, -2.0e-4, 3.0e-4, -4.0e-4

    def exact(x: float, y: float) -> tuple[float, float]:
        return a * x + b * y, c * x + d * y

    bcs = [
        BoundaryCondition("left", "fixed", exact),
        BoundaryCondition("right", "fixed", exact),
        BoundaryCondition("bottom", "fixed", exact),
        BoundaryCondition("top", "fixed", exact),
    ]
    options = SolverOptions(
        max_outer_iterations=50,
        tolerance=1.0e-11,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
    )

    result = SegregatedElasticitySolver2D(mesh, material, bcs, options=options).solve()
    x, y = mesh.cell_centers()

    assert result.converged
    assert "convergence_rate" in result.history[-1]
    assert np.isfinite(result.history[-1]["convergence_rate"])
    assert np.max(np.abs(result.u - (a * x + b * y))) < 1.0e-10
    assert np.max(np.abs(result.v - (c * x + d * y))) < 1.0e-10
    assert np.ptp(result.sigma_xx) < 1.0e-8
    assert np.ptp(result.sigma_yy) < 1.0e-8
    assert np.ptp(result.sigma_xy) < 1.0e-8


def test_pure_bending_displacement_patch_generates_sign_changing_sigma_xx() -> None:
    mesh = CartesianMesh2D(nx=8, ny=4, lx=4.0, ly=1.0)
    material = Material(E=210.0e9, nu=0.3)
    kappa = 1.0e-3
    y0 = 0.5 * mesh.ly

    def exact(x: float, y: float) -> tuple[float, float]:
        return -kappa * x * (y - y0), 0.5 * kappa * x**2

    bcs = [
        BoundaryCondition("left", "fixed", exact),
        BoundaryCondition("right", "fixed", exact),
        BoundaryCondition("bottom", "fixed", exact),
        BoundaryCondition("top", "fixed", exact),
    ]
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-10,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
    )

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        bcs,
        body_force=(0.0, material.lam * kappa),
        options=options,
    ).solve()
    x, y = mesh.cell_centers()
    u_exact = -kappa * x * (y - y0)
    v_exact = 0.5 * kappa * x**2

    assert result.converged
    assert np.max(np.abs(result.u - u_exact)) < 1.0e-5
    assert np.max(np.abs(result.v - v_exact)) < 1.0e-5
    assert np.min(result.sigma_xx) < 0.0
    assert np.max(result.sigma_xx) > 0.0
