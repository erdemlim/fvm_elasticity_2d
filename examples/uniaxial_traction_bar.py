from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvm_elasticity_2d import (  # noqa: E402
    BoundaryCondition,
    CartesianMesh2D,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
)


L = 2.0
H = 1.0
NX = 30
NY = 15
E = 1.0e5
NU = 0.3
RIGHT_TRACTION_X = 1.0e3
LINE_Y = 0.5 * H

CONVERGENCE_PLOT_PATH = Path("uniaxial_traction_convergence.png")
U_LINE_PLOT_PATH = Path("uniaxial_traction_u_line_y05.png")
SIGMA_XX_PLOT_PATH = Path("uniaxial_traction_sigma_xx.png")
ERROR_FIELD_PLOT_PATH = Path("uniaxial_traction_displacement_error.png")
VECTOR_PLOT_PATH = Path("uniaxial_traction_displacement_vectors.png")
CSV_FALLBACK_PATH = Path("uniaxial_traction_line_y05.csv")


def material_constants() -> tuple[Material, float, float, float]:
    """Return material and exact uniaxial-strain constants."""

    material = Material(E=E, nu=NU)
    axial_stiffness = 2.0 * material.mu + material.lam
    eps_xx = RIGHT_TRACTION_X / axial_stiffness
    sigma_yy = material.lam * eps_xx
    return material, axial_stiffness, eps_xx, sigma_yy


def exact_displacement(
    x: float | np.ndarray,
    y: float | np.ndarray,
    eps_xx: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return the laterally constrained uniaxial-strain solution."""

    return eps_xx * x, 0.0 * y


def boundary_conditions(eps_xx: float) -> list[BoundaryCondition]:
    """Use a right traction and exact displacement elsewhere.

    This deliberately isolates the traction term on the right boundary.  The
    top and bottom prescribed displacements represent lateral constraint, so
    the analytical stress state is uniaxial strain rather than traction-free
    uniaxial stress.
    """

    def exact_bc(x: float, y: float) -> tuple[float, float]:
        u, v = exact_displacement(x, y, eps_xx)
        return float(u), float(v)

    return [
        BoundaryCondition("left", "fixed", exact_bc),
        BoundaryCondition("right", "traction", (RIGHT_TRACTION_X, 0.0)),
        BoundaryCondition("bottom", "fixed", exact_bc),
        BoundaryCondition("top", "fixed", exact_bc),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray, eps_xx: float) -> float:
    """Compute the domain-normalized L2 displacement error."""

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, eps_xx)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def line_cut_at_y(mesh: CartesianMesh2D, result, eps_xx: float, y_line: float = LINE_Y) -> dict[str, np.ndarray]:
    """Interpolate the numerical solution to a horizontal line cut."""

    x_centers = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y_centers = (np.arange(mesh.ny) + 0.5) * mesh.dy
    upper = int(np.searchsorted(y_centers, y_line))

    if upper == 0:
        lower = upper = 0
        weight = 0.0
    elif upper >= mesh.ny:
        lower = upper = mesh.ny - 1
        weight = 0.0
    else:
        lower = upper - 1
        weight = float((y_line - y_centers[lower]) / (y_centers[upper] - y_centers[lower]))

    if lower == upper:
        u_num = result.u[lower, :].copy()
    else:
        u_num = (1.0 - weight) * result.u[lower, :] + weight * result.u[upper, :]

    y_values = np.full(mesh.nx, y_line, dtype=float)
    u_exact, _ = exact_displacement(x_centers, y_values, eps_xx)
    return {
        "x": x_centers,
        "y": y_values,
        "u_num": u_num,
        "u_exact": np.asarray(u_exact, dtype=float),
        "u_error": u_num - u_exact,
    }


def save_line_cut_csv(line_data: dict[str, np.ndarray], path: Path = CSV_FALLBACK_PATH) -> None:
    """Write line-cut data when matplotlib is unavailable."""

    table = np.column_stack(
        [
            line_data["x"],
            line_data["y"],
            line_data["u_num"],
            line_data["u_exact"],
            line_data["u_error"],
        ]
    )
    np.savetxt(path, table, delimiter=",", header="x,y,u_num,u_exact,u_error", comments="")


def write_plots(mesh: CartesianMesh2D, result, eps_xx: float) -> None:
    """Save plots comparing the numerical and analytical traction-bar solution."""

    line_data = line_cut_at_y(mesh, result, eps_xx)
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, eps_xx)
    error_magnitude = np.sqrt((result.u - u_exact) ** 2 + (result.v - v_exact) ** 2)
    displacement_magnitude = np.sqrt(result.u**2 + result.v**2)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        history = result.history
        iterations = np.array([entry["iteration"] for entry in history], dtype=int)
        max_measure = np.array([entry["max"] for entry in history], dtype=float)
        res_u = np.array([entry["res_u"] for entry in history], dtype=float)
        res_v = np.array([entry["res_v"] for entry in history], dtype=float)

        fig, ax = plt.subplots()
        ax.semilogy(iterations, max_measure, "o-", label="max measure")
        ax.semilogy(iterations, res_u, "^-", label="res_u")
        ax.semilogy(iterations, res_v, "v-", label="res_v")
        ax.set_xlabel("outer iteration")
        ax.set_ylabel("convergence measure")
        ax.set_title("Uniaxial traction bar convergence history")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(CONVERGENCE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["u_exact"], "-", label="analytical")
        ax.plot(line_data["x"], line_data["u_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, 0.5)")
        ax.set_title("Uniaxial traction bar: u displacement along y = 0.5")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(U_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, result.sigma_xx, shading="auto")
        fig.colorbar(image, ax=ax, label="sigma_xx")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Uniaxial traction bar: numerical sigma_xx")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(SIGMA_XX_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, error_magnitude, shading="auto")
        fig.colorbar(image, ax=ax, label="displacement error magnitude")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Uniaxial traction bar displacement error magnitude")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(ERROR_FIELD_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, displacement_magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="displacement magnitude")
        ax.quiver(x, y, result.u, result.v, color="black", angles="xy", scale_units="xy", scale=0.15)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Uniaxial traction bar displacement vectors")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{U_LINE_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XX_PLOT_PATH.resolve()}")
        print(f"{ERROR_FIELD_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        save_line_cut_csv(line_data)
        print()
        print("Matplotlib was not available; line-cut CSV written instead")
        print(f"{CSV_FALLBACK_PATH.resolve()}")
        print(f"plotting fallback reason: {exc}")


def main() -> None:
    material, axial_stiffness, eps_xx, expected_sigma_yy = material_constants()
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=150,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Uniaxial traction-bar verification")
    print(f"right traction tx = {RIGHT_TRACTION_X:.6e}")
    print(f"axial stiffness 2*mu+lambda = {axial_stiffness:.6e}")
    print(f"exact eps_xx = tx / (2*mu+lambda) = {eps_xx:.6e}")
    print(f"exact sigma_xx = {RIGHT_TRACTION_X:.6e}")
    print(f"exact sigma_yy = lambda*eps_xx = {expected_sigma_yy:.6e}")
    print("left/top/bottom boundaries use exact displacement")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        boundary_conditions(eps_xx),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, eps_xx)
    max_u_error = float(np.max(np.abs(result.u - u_exact)))
    max_v_error = float(np.max(np.abs(result.v - v_exact)))
    l2_error = l2_displacement_error(mesh, result.u, result.v, eps_xx)
    final = result.history[-1]

    sigma_xx_error = result.sigma_xx - RIGHT_TRACTION_X
    sigma_yy_error = result.sigma_yy - expected_sigma_yy

    applied_force_x = RIGHT_TRACTION_X * H
    estimated_left_reaction_x = -float(np.mean(result.sigma_xx[:, 0]) * H)
    force_balance_error = estimated_left_reaction_x + applied_force_x
    relative_force_balance_error = abs(force_balance_error) / max(abs(applied_force_x), 1.0)

    print()
    print("Uniaxial traction-bar summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_exact|: {max_u_error:.6e}")
    print(f"max |v-v_exact|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"mean sigma_xx: {np.mean(result.sigma_xx):.6e}")
    print(f"expected sigma_xx: {RIGHT_TRACTION_X:.6e}")
    print(f"max |sigma_xx-exact|: {np.max(np.abs(sigma_xx_error)):.6e}")
    print(f"mean sigma_yy: {np.mean(result.sigma_yy):.6e}")
    print(f"expected sigma_yy: {expected_sigma_yy:.6e}")
    print(f"max |sigma_yy-exact|: {np.max(np.abs(sigma_yy_error)):.6e}")
    print(f"max |sigma_xy|: {np.max(np.abs(result.sigma_xy)):.6e}")
    print(f"applied right force Fx: {applied_force_x:.6e}")
    print(f"estimated left reaction Fx: {estimated_left_reaction_x:.6e}")
    print(f"relative force balance error: {relative_force_balance_error:.6e}")

    write_plots(mesh, result, eps_xx)


if __name__ == "__main__":
    main()
