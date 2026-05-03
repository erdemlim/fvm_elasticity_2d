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
NY = 1
E = 1.0e5
NU = 0.3
RIGHT_TRACTION_X = 1.0e3

CONVERGENCE_PLOT_PATH = Path("traction_bar_physical_convergence.png")
U_LINE_PLOT_PATH = Path("traction_bar_physical_u_line.png")
SIGMA_XX_PLOT_PATH = Path("traction_bar_physical_sigma_xx.png")
VECTOR_PLOT_PATH = Path("traction_bar_physical_displacement_vectors.png")


def material_constants() -> tuple[Material, float, float, float]:
    """Return material and analytical uniaxial-strain reference values."""

    material = Material(E=E, nu=NU)
    axial_stiffness = 2.0 * material.mu + material.lam
    eps_xx = RIGHT_TRACTION_X / axial_stiffness
    sigma_yy = material.lam * eps_xx
    return material, axial_stiffness, eps_xx, sigma_yy


def analytical_solution(
    x: np.ndarray,
    y: np.ndarray,
    eps_xx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference solution used only for post-solve comparison."""

    return eps_xx * x, np.zeros_like(y)


def physical_boundary_conditions() -> list[BoundaryCondition]:
    """Use only support/traction boundary conditions, not exact displacements."""

    return [
        BoundaryCondition("left", "fixed", (0.0, 0.0)),
        BoundaryCondition("right", "traction", (RIGHT_TRACTION_X, 0.0)),
        BoundaryCondition("bottom", "symmetry_y"),
        BoundaryCondition("top", "symmetry_y"),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray, eps_xx: float) -> float:
    """Compute the L2 displacement error against the analytical reference."""

    x, y = mesh.cell_centers()
    u_ref, v_ref = analytical_solution(x, y, eps_xx)
    squared_error = (u - u_ref) ** 2 + (v - v_ref) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def write_plots(mesh: CartesianMesh2D, result, eps_xx: float) -> None:
    """Save visual comparisons for the physical-BC traction bar."""

    x, y = mesh.cell_centers()
    u_ref, v_ref = analytical_solution(x, y, eps_xx)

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
        ax.set_title("Physical-BC traction bar convergence")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(CONVERGENCE_PLOT_PATH, dpi=200)
        plt.close(fig)

        x_line = x[0, :]
        fig, ax = plt.subplots()
        ax.plot(x_line, u_ref[0, :], "-", label="analytical")
        ax.plot(x_line, result.u[0, :], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.set_title("Physical-BC traction bar: axial displacement")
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
        ax.set_title("Physical-BC traction bar: numerical sigma_xx")
        ax.set_aspect("auto")
        fig.tight_layout()
        fig.savefig(SIGMA_XX_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        displacement_magnitude = np.sqrt(result.u**2 + result.v**2)
        image = ax.pcolormesh(x, y, displacement_magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="displacement magnitude")
        ax.quiver(x, y, result.u, result.v, color="black", angles="xy", scale_units="xy", scale=0.05)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Physical-BC traction bar displacement vectors")
        ax.set_aspect("auto")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{U_LINE_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XX_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        print()
        print(f"Matplotlib was not available; plotting skipped: {exc}")


def main() -> None:
    material, axial_stiffness, eps_xx, expected_sigma_yy = material_constants()
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-8,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Traction bar with physical boundary conditions")
    print("Boundary conditions:")
    print("  left:   fixed (u=0, v=0)")
    print(f"  right:  traction (tx={RIGHT_TRACTION_X:.6e}, ty=0)")
    print("  bottom: symmetry_y (v=0, du/dy=0)")
    print("  top:    symmetry_y (v=0, du/dy=0)")
    print()
    print("Analytical reference for this laterally constrained bar:")
    print(f"  eps_xx = tx / (2*mu+lambda) = {eps_xx:.6e}")
    print(f"  sigma_xx = {RIGHT_TRACTION_X:.6e}")
    print(f"  sigma_yy = lambda*eps_xx = {expected_sigma_yy:.6e}")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        physical_boundary_conditions(),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    x, y = mesh.cell_centers()
    u_ref, v_ref = analytical_solution(x, y, eps_xx)
    final = result.history[-1]

    max_u_error = float(np.max(np.abs(result.u - u_ref)))
    max_v_error = float(np.max(np.abs(result.v - v_ref)))
    l2_error = l2_displacement_error(mesh, result.u, result.v, eps_xx)

    applied_force_x = RIGHT_TRACTION_X * H
    estimated_left_reaction_x = -float(np.mean(result.sigma_xx[:, 0]) * H)
    force_balance_error = estimated_left_reaction_x + applied_force_x
    relative_force_balance_error = abs(force_balance_error) / max(abs(applied_force_x), 1.0)

    print()
    print("Physical-BC traction bar summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_ref|: {max_u_error:.6e}")
    print(f"max |v-v_ref|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"mean sigma_xx: {np.mean(result.sigma_xx):.6e}")
    print(f"expected sigma_xx: {RIGHT_TRACTION_X:.6e}")
    print(f"mean sigma_yy: {np.mean(result.sigma_yy):.6e}")
    print(f"expected sigma_yy: {expected_sigma_yy:.6e}")
    print(f"max |sigma_xy|: {np.max(np.abs(result.sigma_xy)):.6e}")
    print(f"applied right force Fx: {applied_force_x:.6e}")
    print(f"estimated left reaction Fx: {estimated_left_reaction_x:.6e}")
    print(f"relative force balance error: {relative_force_balance_error:.6e}")

    write_plots(mesh, result, eps_xx)


if __name__ == "__main__":
    main()
