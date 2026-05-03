from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvm_elasticity_2d import (  # noqa: E402
    BoundaryCondition,
    CartesianMesh2D,
    ElasticityResult,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
    compute_strain_stress,
)
from fvm_elasticity_2d.assembly import assemble_u_system, assemble_v_system, coupling_from_u  # noqa: E402
from fvm_elasticity_2d.fields import vector_to_field  # noqa: E402


L = 4.0
H = 1.0
E = 210.0e9
NU = 0.3
TOP_TRACTION_Y = -1.0e6
UNIT_THICKNESS = 1.0


def beam_reference_values() -> dict[str, float]:
    q = abs(TOP_TRACTION_Y)
    second_moment = H**3 / 12.0
    max_moment = q * L**2 / 2.0
    return {
        "q": q,
        "I": second_moment,
        "tip_deflection": q * L**4 / (8.0 * E * second_moment),
        "max_moment": max_moment,
        "max_bending_stress": max_moment * (H / 2.0) / second_moment,
    }


def make_boundary_conditions() -> list[BoundaryCondition]:
    """Boundary conditions for the cantilever study."""

    return [
        BoundaryCondition("left", "fixed", (0.0, 0.0)),
        BoundaryCondition("right", "traction", (0.0, 0.0)),
        BoundaryCondition("top", "traction", (0.0, TOP_TRACTION_Y)),
        BoundaryCondition("bottom", "traction", (0.0, 0.0)),
    ]


def solve_cantilever(nx: int, ny: int, *, verbose: bool = False) -> tuple[CartesianMesh2D, Material, ElasticityResult]:
    mesh = CartesianMesh2D(nx=nx, ny=ny, lx=L, ly=H)
    material = Material(E=E, nu=NU)
    options = SolverOptions(
        max_outer_iterations=500,
        tolerance=1.0e-8,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=verbose,
        print_frequency=1,
    )
    result = SegregatedElasticitySolver2D(mesh, material, make_boundary_conditions(), options=options).solve()
    return mesh, material, result


def total_applied_vertical_force(mesh: CartesianMesh2D) -> float:
    return TOP_TRACTION_Y * mesh.lx * UNIT_THICKNESS


def reconstruct_left_boundary_tractions(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> dict[str, np.ndarray]:
    """Reconstruct support tractions from the fixed left boundary.

    The left outward normal is ``n = (-1, 0)``.  The boundary traction acting on
    the solid is therefore ``t = sigma . n = (-sigma_xx, -sigma_xy)``.  Because
    the fixed boundary prescribes ``u = v = 0`` along the whole edge, tangential
    derivatives at that boundary are zero in this reconstruction.
    """

    y_values = np.zeros(mesh.ny, dtype=float)
    traction_x = np.zeros(mesh.ny, dtype=float)
    traction_y = np.zeros(mesh.ny, dtype=float)
    sigma_xx = np.zeros(mesh.ny, dtype=float)
    sigma_xy = np.zeros(mesh.ny, dtype=float)
    normal_distance = 0.5 * mesh.dx

    for j in range(mesh.ny):
        u_p = result.u[j, 0]
        v_p = result.v[j, 0]

        du_dx = u_p / normal_distance
        dv_dx = v_p / normal_distance
        du_dy = 0.0
        dv_dy = 0.0

        eps_xx = du_dx
        eps_yy = dv_dy
        eps_xy = 0.5 * (du_dy + dv_dx)

        sigma_xx[j] = (2.0 * material.mu + material.lam) * eps_xx + material.lam * eps_yy
        sigma_xy[j] = 2.0 * material.mu * eps_xy
        y_values[j] = (j + 0.5) * mesh.dy
        traction_x[j] = -sigma_xx[j]
        traction_y[j] = -sigma_xy[j]

    return {
        "y": y_values,
        "traction_x": traction_x,
        "traction_y": traction_y,
        "sigma_xx": sigma_xx,
        "sigma_xy": sigma_xy,
    }


def estimate_left_reaction_force(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> tuple[float, float]:
    tractions = reconstruct_left_boundary_tractions(mesh, material, result)
    face_length = mesh.dy * UNIT_THICKNESS
    reaction_x = float(np.sum(tractions["traction_x"]) * face_length)
    reaction_y = float(np.sum(tractions["traction_y"]) * face_length)
    return reaction_x, reaction_y


def algebraic_left_dirichlet_forces(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> dict[str, np.ndarray]:
    """Compute left fixed-boundary forces from the assembled Dirichlet terms.

    For the current cantilever, the left boundary value is ``uB = vB = 0``.
    The support force acting on the solid is therefore estimated as
    ``aB * (phiB - phiP)`` for each displacement component, using the same
    half-cell boundary coefficients that are inserted into the assembled matrix.
    """

    y_values = (np.arange(mesh.ny) + 0.5) * mesh.dy
    coeff_u = (2.0 * material.mu + material.lam) * mesh.dy / (0.5 * mesh.dx)
    coeff_v = material.mu * mesh.dy / (0.5 * mesh.dx)
    force_x = coeff_u * (0.0 - result.u[:, 0]) * UNIT_THICKNESS
    force_y = coeff_v * (0.0 - result.v[:, 0]) * UNIT_THICKNESS
    return {"y": y_values, "force_x": force_x, "force_y": force_y}


def algebraic_left_reaction_force_and_moment(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> tuple[float, float, float]:
    forces = algebraic_left_dirichlet_forces(mesh, material, result)
    y0 = 0.5 * mesh.ly
    reaction_x = float(np.sum(forces["force_x"]))
    reaction_y = float(np.sum(forces["force_y"]))
    moment = float(np.sum(-(forces["y"] - y0) * forces["force_x"]))
    return reaction_x, reaction_y, moment


def applied_top_moment_about_fixed_midheight(mesh: CartesianMesh2D) -> float:
    moment = 0.0
    force_y_per_face = TOP_TRACTION_Y * mesh.dx * UNIT_THICKNESS
    for i in range(mesh.nx):
        x = (i + 0.5) * mesh.dx
        moment += x * force_y_per_face
    return float(moment)


def reaction_moment_about_fixed_midheight(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> float:
    tractions = reconstruct_left_boundary_tractions(mesh, material, result)
    y0 = 0.5 * mesh.ly
    face_length = mesh.dy * UNIT_THICKNESS
    moment = 0.0
    for y, tx, ty in zip(tractions["y"], tractions["traction_x"], tractions["traction_y"]):
        force_x = tx * face_length
        force_y = ty * face_length
        moment += 0.0 * force_y - (y - y0) * force_x
    return float(moment)


def print_root_stress_profile(mesh: CartesianMesh2D, result: ElasticityResult) -> None:
    print()
    print("Root cell stress profile")
    print(f"{'j':>4} {'y':>12} {'sigma_xx':>14} {'sigma_xy':>14}")
    for j in range(mesh.ny):
        y = (j + 0.5) * mesh.dy
        print(f"{j:4d} {y:12.6e} {result.sigma_xx[j, 0]:14.6e} {result.sigma_xy[j, 0]:14.6e}")


def _x_derivative_on_row(field: np.ndarray, mesh: CartesianMesh2D, row: int) -> np.ndarray:
    derivative = np.zeros(mesh.nx, dtype=float)
    if mesh.nx == 1:
        return derivative
    derivative[0] = (field[row, 1] - field[row, 0]) / mesh.dx
    derivative[-1] = (field[row, -1] - field[row, -2]) / mesh.dx
    if mesh.nx > 2:
        derivative[1:-1] = (field[row, 2:] - field[row, :-2]) / (2.0 * mesh.dx)
    return derivative


def _y_derivative_at_horizontal_boundary(
    field: np.ndarray,
    mesh: CartesianMesh2D,
    side: str,
) -> np.ndarray:
    if mesh.ny == 1:
        return np.zeros(mesh.nx, dtype=float)
    if side == "top":
        return (field[-1, :] - field[-2, :]) / mesh.dy
    if side == "bottom":
        return (field[1, :] - field[0, :]) / mesh.dy
    raise ValueError("side must be 'top' or 'bottom'.")


def horizontal_boundary_traction_consistency(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
    side: str,
    prescribed_traction: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Estimate ``sigma . n - prescribed_traction`` on a horizontal boundary."""

    if side not in {"top", "bottom"}:
        raise ValueError("side must be 'top' or 'bottom'.")

    row = mesh.ny - 1 if side == "top" else 0
    normal_y = 1.0 if side == "top" else -1.0

    du_dx = _x_derivative_on_row(result.u, mesh, row)
    dv_dx = _x_derivative_on_row(result.v, mesh, row)
    du_dy = _y_derivative_at_horizontal_boundary(result.u, mesh, side)
    dv_dy = _y_derivative_at_horizontal_boundary(result.v, mesh, side)

    sigma_xy = material.mu * (du_dy + dv_dx)
    sigma_yy = material.lam * du_dx + (2.0 * material.mu + material.lam) * dv_dy

    computed_tx = normal_y * sigma_xy
    computed_ty = normal_y * sigma_yy
    prescribed_tx, prescribed_ty = prescribed_traction

    return {
        "x": (np.arange(mesh.nx) + 0.5) * mesh.dx,
        "computed_tx": computed_tx,
        "computed_ty": computed_ty,
        "error_tx": computed_tx - prescribed_tx,
        "error_ty": computed_ty - prescribed_ty,
    }


def _print_error_stats(label: str, values: np.ndarray) -> None:
    rms = float(np.sqrt(np.mean(values**2)))
    print(f"{label} min/max/rms: {np.min(values):.6e}, {np.max(values):.6e}, {rms:.6e}")


def print_traction_consistency(mesh: CartesianMesh2D, material: Material, result: ElasticityResult) -> None:
    print()
    print("Traction boundary consistency")
    for side, prescribed in [("top", (0.0, TOP_TRACTION_Y)), ("bottom", (0.0, 0.0))]:
        check = horizontal_boundary_traction_consistency(mesh, material, result, side, prescribed)
        print(f"{side} boundary prescribed traction: tx={prescribed[0]:.6e}, ty={prescribed[1]:.6e}")
        _print_error_stats("  computed tx", check["computed_tx"])
        _print_error_stats("  computed ty", check["computed_ty"])
        _print_error_stats("  tx error", check["error_tx"])
        _print_error_stats("  ty error", check["error_ty"])


def solve_cantilever_without_coupling(nx: int, ny: int) -> tuple[CartesianMesh2D, Material, ElasticityResult]:
    mesh = CartesianMesh2D(nx=nx, ny=ny, lx=L, ly=H)
    material = Material(E=E, nu=NU)
    zero_field = np.zeros(mesh.shape, dtype=float)
    bcs = make_boundary_conditions()

    au, bu = assemble_u_system(mesh, material, zero_field, None, bcs)
    u = spsolve(au, bu)
    av, bv = assemble_v_system(mesh, material, zero_field, None, bcs)
    v = spsolve(av, bv)

    u_field = vector_to_field(u, mesh)
    v_field = vector_to_field(v, mesh)
    post = compute_strain_stress(mesh, material, u_field, v_field, bcs)
    return (
        mesh,
        material,
        ElasticityResult(
            u=u_field,
            v=v_field,
            sigma_xx=post["sigma_xx"],
            sigma_yy=post["sigma_yy"],
            sigma_xy=post["sigma_xy"],
            sigma_zz=post["sigma_zz"],
            sigma_vm=post["sigma_vm"],
            strain_xx=post["strain_xx"],
            strain_yy=post["strain_yy"],
            strain_xy=post["strain_xy"],
            history=[],
            converged=True,
            iterations=1,
            metadata={"diagnostic": "zero_coupling"},
        ),
    )


def print_zero_coupling_comparison(
    reference_result: ElasticityResult,
    reference: dict[str, float],
) -> None:
    mesh, material, result = solve_cantilever_without_coupling(40, 10)
    diagnostics = diagnostics_for_result(mesh, material, result, reference)
    coupled_tip = float(np.mean(reference_result.v[:, -1]))
    coupled_vm = float(np.max(reference_result.sigma_vm))

    print()
    print("Zero-coupling experiment")
    print(f"coupled tip displacement: {coupled_tip:.6e}")
    print(f"zero-coupling tip displacement: {diagnostics['tip_v']:.6e}")
    print(f"zero/coupled tip displacement ratio: {diagnostics['tip_v'] / coupled_tip:.6e}")
    print(f"coupled max von Mises: {coupled_vm:.6e}")
    print(f"zero-coupling max von Mises: {diagnostics['max_sigma_vm']:.6e}")
    print(f"zero/coupled von Mises ratio: {diagnostics['max_sigma_vm'] / coupled_vm:.6e}")


def print_manufactured_mixed_derivative_check() -> None:
    mesh = CartesianMesh2D(nx=5, ny=5, lx=2.5, ly=2.0)
    material = Material(E=E, nu=NU)
    x, y = mesh.cell_centers()
    u = x * y
    i = 2
    j = 2
    numerical = coupling_from_u(mesh, material, u, i, j, None)
    expected = (material.lam + material.mu) * mesh.dx * mesh.dy

    print()
    print("Manufactured mixed-derivative check: u = x*y")
    print(f"cell: i={i}, j={j}")
    print(f"coupling_from_u numerical: {numerical:.6e}")
    print(f"expected (lambda + mu) * dx * dy: {expected:.6e}")
    print(f"relative error: {abs(numerical - expected) / abs(expected):.6e}")


def solve_pure_bending_patch(
    nx: int = 40,
    ny: int = 10,
    kappa: float = 1.0e-3,
) -> tuple[CartesianMesh2D, Material, ElasticityResult, np.ndarray, np.ndarray]:
    mesh = CartesianMesh2D(nx=nx, ny=ny, lx=L, ly=H)
    material = Material(E=E, nu=NU)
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
        max_outer_iterations=200,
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
    return mesh, material, result, u_exact, v_exact


def print_pure_bending_patch_check() -> None:
    mesh, material, result, u_exact, v_exact = solve_pure_bending_patch()
    y0 = 0.5 * mesh.ly
    kappa = 1.0e-3
    expected_sigma_xx_bottom = (2.0 * material.mu + material.lam) * (-kappa * (0.5 * mesh.dy - y0))
    expected_sigma_xx_top = (2.0 * material.mu + material.lam) * (-kappa * ((mesh.ny - 0.5) * mesh.dy - y0))

    print()
    print("Pure bending displacement patch check")
    print("Field: u=-kappa*x*(y-y0), v=0.5*kappa*x^2")
    print(f"consistent plane-strain body force fy=lambda*kappa: {material.lam * kappa:.6e}")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"max |u-u_exact|: {np.max(np.abs(result.u - u_exact)):.6e}")
    print(f"max |v-v_exact|: {np.max(np.abs(result.v - v_exact)):.6e}")
    print(f"sigma_xx min/max: {np.min(result.sigma_xx):.6e}, {np.max(result.sigma_xx):.6e}")
    print(f"sigma_xy min/max: {np.min(result.sigma_xy):.6e}, {np.max(result.sigma_xy):.6e}")
    print(f"expected sigma_xx near bottom/top: {expected_sigma_xx_bottom:.6e}, {expected_sigma_xx_top:.6e}")

    print("root sigma_xx profile for pure bending patch")
    print(f"{'j':>4} {'y':>12} {'sigma_xx':>14} {'sigma_xy':>14}")
    for j in range(mesh.ny):
        y = (j + 0.5) * mesh.dy
        print(f"{j:4d} {y:12.6e} {result.sigma_xx[j, 0]:14.6e} {result.sigma_xy[j, 0]:14.6e}")


def stress_ranges(result: ElasticityResult) -> dict[str, tuple[float, float]]:
    return {
        "sigma_xx": (float(np.min(result.sigma_xx)), float(np.max(result.sigma_xx))),
        "sigma_yy": (float(np.min(result.sigma_yy)), float(np.max(result.sigma_yy))),
        "sigma_xy": (float(np.min(result.sigma_xy)), float(np.max(result.sigma_xy))),
        "sigma_vm": (float(np.min(result.sigma_vm)), float(np.max(result.sigma_vm))),
    }


def max_abs_stress_components(result: ElasticityResult) -> tuple[float, float, float]:
    return (
        float(np.max(np.abs(result.sigma_xx))),
        float(np.max(np.abs(result.sigma_xy))),
        float(np.max(result.sigma_vm)),
    )


def diagnostics_for_result(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
    reference: dict[str, float],
) -> dict[str, float]:
    tip_v = float(np.mean(result.v[:, -1]))
    max_abs_sigma_xx, max_abs_sigma_xy, max_sigma_vm = max_abs_stress_components(result)
    applied_y = total_applied_vertical_force(mesh)
    body_force_y = 0.0
    reaction_x, reaction_y = estimate_left_reaction_force(mesh, material, result)
    algebraic_reaction_x, algebraic_reaction_y, algebraic_reaction_moment = (
        algebraic_left_reaction_force_and_moment(mesh, material, result)
    )
    force_balance_y = reaction_y + applied_y + body_force_y
    force_scale = max(abs(applied_y) + abs(body_force_y), 1.0)
    applied_moment = applied_top_moment_about_fixed_midheight(mesh)
    reaction_moment = reaction_moment_about_fixed_midheight(mesh, material, result)
    body_moment = 0.0
    moment_balance = reaction_moment + applied_moment + body_moment
    moment_scale = max(abs(applied_moment) + abs(body_moment), 1.0)

    return {
        "tip_v": tip_v,
        "tip_ratio": abs(tip_v) / reference["tip_deflection"],
        "max_abs_sigma_xx": max_abs_sigma_xx,
        "max_abs_sigma_xy": max_abs_sigma_xy,
        "max_sigma_vm": max_sigma_vm,
        "stress_ratio": max_sigma_vm / reference["max_bending_stress"],
        "applied_y": applied_y,
        "body_force_y": body_force_y,
        "reaction_x": reaction_x,
        "reaction_y": reaction_y,
        "algebraic_reaction_x": algebraic_reaction_x,
        "algebraic_reaction_y": algebraic_reaction_y,
        "force_balance_y": force_balance_y,
        "force_balance_error": abs(force_balance_y) / force_scale,
        "applied_moment": applied_moment,
        "reaction_moment": reaction_moment,
        "algebraic_reaction_moment": algebraic_reaction_moment,
        "body_moment": body_moment,
        "moment_balance": moment_balance,
        "moment_balance_error": abs(moment_balance) / moment_scale,
    }


def print_current_setup_diagnostics(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
    reference: dict[str, float],
) -> None:
    diagnostics = diagnostics_for_result(mesh, material, result, reference)
    ranges = stress_ranges(result)

    root_v = float(np.mean(result.v[:, 0]))
    max_abs_sigma_xx = diagnostics["max_abs_sigma_xx"]
    max_abs_sigma_xy = diagnostics["max_abs_sigma_xy"]

    print()
    print("Cantilever beam summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"mean root v: {root_v:.6e}")
    print(f"numerical mean tip displacement: {diagnostics['tip_v']:.6e}")
    print(f"reference tip displacement: {reference['tip_deflection']:.6e}")
    print(f"numerical/reference tip displacement ratio: {diagnostics['tip_ratio']:.6e}")
    print(f"numerical max von Mises stress: {diagnostics['max_sigma_vm']:.6e}")
    print(f"reference max bending stress: {reference['max_bending_stress']:.6e}")
    print(f"numerical/reference stress ratio: {diagnostics['stress_ratio']:.6e}")

    print()
    print("Stress component ranges")
    for name, (minimum, maximum) in ranges.items():
        print(f"{name} min/max: {minimum:.6e}, {maximum:.6e}")

    if max_abs_sigma_xx < 0.5 * max_abs_sigma_xy:
        print(
            "WARNING: max |sigma_xx| is much smaller than max |sigma_xy|; "
            "this response may be shear-dominated rather than bending-dominated."
        )

    print()
    print("Vertical force balance")
    print(f"top traction applied force Fy: {diagnostics['applied_y']:.6e}")
    print(f"body force Fy: {diagnostics['body_force_y']:.6e}")
    print(f"estimated left reaction Fy: {diagnostics['reaction_y']:.6e}")
    print(f"algebraic left reaction Fy: {diagnostics['algebraic_reaction_y']:.6e}")
    print(f"reaction + applied + body: {diagnostics['force_balance_y']:.6e}")
    print(f"relative force balance error: {diagnostics['force_balance_error']:.6e}")

    print()
    print("Moment balance about fixed-end mid-height")
    print(f"top traction applied moment Mz: {diagnostics['applied_moment']:.6e}")
    print(f"reference reaction moment Mz: {reference['max_moment']:.6e}")
    print(f"estimated left reaction moment Mz: {diagnostics['reaction_moment']:.6e}")
    print(f"algebraic left reaction moment Mz: {diagnostics['algebraic_reaction_moment']:.6e}")
    print(f"body moment Mz: {diagnostics['body_moment']:.6e}")
    print(f"reaction + applied + body moment: {diagnostics['moment_balance']:.6e}")
    print(f"relative moment balance error: {diagnostics['moment_balance_error']:.6e}")

    print_root_stress_profile(mesh, result)
    print_traction_consistency(mesh, material, result)


def main() -> None:
    reference = beam_reference_values()

    print("Euler-Bernoulli reference")
    print(f"q: {reference['q']:.6e}")
    print(f"I: {reference['I']:.6e}")
    print(f"tip displacement: {reference['tip_deflection']:.6e}")
    print(f"max moment: {reference['max_moment']:.6e}")
    print(f"max bending stress: {reference['max_bending_stress']:.6e}")

    print()
    print("Cantilever beam convergence")
    mesh, material, result = solve_cantilever(40, 10, verbose=True)
    print_current_setup_diagnostics(mesh, material, result, reference)
    print_zero_coupling_comparison(result, reference)
    print_manufactured_mixed_derivative_check()
    print_pure_bending_patch_check()


if __name__ == "__main__":
    main()
