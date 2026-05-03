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
RIGHT_TRACTION_Y = 1.0e3
LINE_Y = 0.5 * H

CONVERGENCE_PLOT_PATH = Path("right_face_shear_convergence.png")
V_LINE_PLOT_PATH = Path("right_face_shear_v_line_y05.png")
SIGMA_XY_PLOT_PATH = Path("right_face_shear_sigma_xy.png")
ERROR_FIELD_PLOT_PATH = Path("right_face_shear_displacement_error.png")
VECTOR_PLOT_PATH = Path("right_face_shear_displacement_vectors.png")


def material_constants() -> tuple[Material, float]:
    """Return material and exact engineering shear strain."""

    material = Material(E=E, nu=NU)
    gamma = RIGHT_TRACTION_Y / material.mu
    return material, gamma


def exact_displacement(
    x: float | np.ndarray,
    y: float | np.ndarray,
    gamma: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return a simple shear field with sigma_xy = mu * gamma."""

    return 0.0 * y, gamma * x


def boundary_conditions(gamma: float) -> list[BoundaryCondition]:
    """Use right-face shear traction and exact displacement elsewhere."""

    def exact_bc(x: float, y: float) -> tuple[float, float]:
        u, v = exact_displacement(x, y, gamma)
        return float(u), float(v)

    return [
        BoundaryCondition("left", "fixed", exact_bc),
        BoundaryCondition("right", "traction", (0.0, RIGHT_TRACTION_Y)),
        BoundaryCondition("bottom", "fixed", exact_bc),
        BoundaryCondition("top", "fixed", exact_bc),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray, gamma: float) -> float:
    """Compute the domain-normalized L2 displacement error."""

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, gamma)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def line_cut_at_y(mesh: CartesianMesh2D, result, gamma: float, y_line: float = LINE_Y) -> dict[str, np.ndarray]:
    """Interpolate vertical displacement to a horizontal line cut."""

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
        v_num = result.v[lower, :].copy()
    else:
        v_num = (1.0 - weight) * result.v[lower, :] + weight * result.v[upper, :]

    y_values = np.full(mesh.nx, y_line, dtype=float)
    _, v_exact = exact_displacement(x_centers, y_values, gamma)
    return {
        "x": x_centers,
        "y": y_values,
        "v_num": v_num,
        "v_exact": np.asarray(v_exact, dtype=float),
        "v_error": v_num - v_exact,
    }


def write_plots(mesh: CartesianMesh2D, result, gamma: float) -> None:
    """Save plots comparing the numerical and analytical shear solution."""

    line_data = line_cut_at_y(mesh, result, gamma)
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, gamma)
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
        ax.set_title("Right-face shear traction convergence history")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(CONVERGENCE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["v_exact"], "-", label="analytical")
        ax.plot(line_data["x"], line_data["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, 0.5)")
        ax.set_title("Right-face shear traction: v displacement along y = 0.5")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(V_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, result.sigma_xy, shading="auto")
        fig.colorbar(image, ax=ax, label="sigma_xy")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Right-face shear traction: numerical sigma_xy")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(SIGMA_XY_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, error_magnitude, shading="auto")
        fig.colorbar(image, ax=ax, label="displacement error magnitude")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Right-face shear traction displacement error magnitude")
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
        ax.set_title("Right-face shear traction displacement vectors")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{V_LINE_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XY_PLOT_PATH.resolve()}")
        print(f"{ERROR_FIELD_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        print()
        print(f"Matplotlib was not available; plotting skipped: {exc}")


def main() -> None:
    material, gamma = material_constants()
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=150,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Right-face shear-traction verification")
    print(f"right-face traction vector = (0, {RIGHT_TRACTION_Y:.6e})")
    print("On the right face this is shear traction, so exact sigma_xy equals ty.")
    print(f"exact gamma = ty / mu = {gamma:.6e}")
    print(f"exact sigma_xy = {RIGHT_TRACTION_Y:.6e}")
    print("left/top/bottom boundaries use exact displacement")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        boundary_conditions(gamma),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, gamma)
    max_u_error = float(np.max(np.abs(result.u - u_exact)))
    max_v_error = float(np.max(np.abs(result.v - v_exact)))
    l2_error = l2_displacement_error(mesh, result.u, result.v, gamma)
    final = result.history[-1]

    applied_force_y = RIGHT_TRACTION_Y * H
    estimated_left_reaction_y = -float(np.mean(result.sigma_xy[:, 0]) * H)
    force_balance_error = estimated_left_reaction_y + applied_force_y
    relative_force_balance_error = abs(force_balance_error) / max(abs(applied_force_y), 1.0)

    print()
    print("Right-face shear-traction summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_exact|: {max_u_error:.6e}")
    print(f"max |v-v_exact|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"mean sigma_xy: {np.mean(result.sigma_xy):.6e}")
    print(f"expected sigma_xy: {RIGHT_TRACTION_Y:.6e}")
    print(f"max |sigma_xy-exact|: {np.max(np.abs(result.sigma_xy - RIGHT_TRACTION_Y)):.6e}")
    print(f"max |sigma_xx|: {np.max(np.abs(result.sigma_xx)):.6e}")
    print(f"max |sigma_yy|: {np.max(np.abs(result.sigma_yy)):.6e}")
    print(f"applied right force Fy: {applied_force_y:.6e}")
    print(f"estimated left reaction Fy: {estimated_left_reaction_y:.6e}")
    print(f"relative force balance error: {relative_force_balance_error:.6e}")

    write_plots(mesh, result, gamma)


if __name__ == "__main__":
    main()
