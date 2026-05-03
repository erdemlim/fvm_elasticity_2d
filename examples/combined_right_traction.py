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
RIGHT_TRACTION_Y = 6.0e2
U_OFFSET = 1.0e-2
V_OFFSET = -2.0e-2
LINE_Y = 0.5 * H

CONVERGENCE_PLOT_PATH = Path("combined_right_traction_convergence.png")
U_LINE_PLOT_PATH = Path("combined_right_traction_u_line_y05.png")
V_LINE_PLOT_PATH = Path("combined_right_traction_v_line_y05.png")
SIGMA_XX_PLOT_PATH = Path("combined_right_traction_sigma_xx.png")
SIGMA_XY_PLOT_PATH = Path("combined_right_traction_sigma_xy.png")
VECTOR_PLOT_PATH = Path("combined_right_traction_vectors.png")


def material_constants() -> tuple[Material, float, float, float]:
    """Return material and analytical normal/shear strain slopes."""

    material = Material(E=E, nu=NU)
    axial_stiffness = 2.0 * material.mu + material.lam
    eps_xx = RIGHT_TRACTION_X / axial_stiffness
    gamma_xy = RIGHT_TRACTION_Y / material.mu
    sigma_yy = material.lam * eps_xx
    return material, eps_xx, gamma_xy, sigma_yy


def analytical_solution(
    x: np.ndarray,
    y: np.ndarray,
    eps_xx: float,
    gamma_xy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference displacement used only after solving."""

    return U_OFFSET + eps_xx * x, V_OFFSET + gamma_xy * x


def boundary_conditions() -> list[BoundaryCondition]:
    """Use only solver BCs, not the analytical field as a boundary function."""

    return [
        BoundaryCondition("left", "fixed", (U_OFFSET, V_OFFSET)),
        BoundaryCondition("right", "traction", (RIGHT_TRACTION_X, RIGHT_TRACTION_Y)),
        BoundaryCondition("bottom", "zero_gradient"),
        BoundaryCondition("top", "zero_gradient"),
    ]


def l2_displacement_error(
    mesh: CartesianMesh2D,
    u: np.ndarray,
    v: np.ndarray,
    eps_xx: float,
    gamma_xy: float,
) -> float:
    """Compute the L2 displacement error against the analytical reference."""

    x, y = mesh.cell_centers()
    u_ref, v_ref = analytical_solution(x, y, eps_xx, gamma_xy)
    squared_error = (u - u_ref) ** 2 + (v - v_ref) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def interpolate_line(mesh: CartesianMesh2D, result, eps_xx: float, gamma_xy: float) -> dict[str, np.ndarray]:
    """Interpolate u and v to a horizontal line cut."""

    x_centers = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y_centers = (np.arange(mesh.ny) + 0.5) * mesh.dy
    upper = int(np.searchsorted(y_centers, LINE_Y))

    if upper == 0:
        lower = upper = 0
        weight = 0.0
    elif upper >= mesh.ny:
        lower = upper = mesh.ny - 1
        weight = 0.0
    else:
        lower = upper - 1
        weight = float((LINE_Y - y_centers[lower]) / (y_centers[upper] - y_centers[lower]))

    if lower == upper:
        u_num = result.u[lower, :].copy()
        v_num = result.v[lower, :].copy()
    else:
        u_num = (1.0 - weight) * result.u[lower, :] + weight * result.u[upper, :]
        v_num = (1.0 - weight) * result.v[lower, :] + weight * result.v[upper, :]

    y_values = np.full(mesh.nx, LINE_Y)
    u_ref, v_ref = analytical_solution(x_centers, y_values, eps_xx, gamma_xy)
    return {
        "x": x_centers,
        "y": y_values,
        "u_num": u_num,
        "v_num": v_num,
        "u_ref": np.asarray(u_ref, dtype=float),
        "v_ref": np.asarray(v_ref, dtype=float),
    }


def write_plots(mesh: CartesianMesh2D, result, eps_xx: float, gamma_xy: float) -> None:
    """Save convergence, displacement, stress, and vector plots."""

    line = interpolate_line(mesh, result, eps_xx, gamma_xy)
    x, y = mesh.cell_centers()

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
        ax.set_title("Combined right-face traction convergence")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(CONVERGENCE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line["x"], line["u_ref"], "-", label="analytical")
        ax.plot(line["x"], line["u_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, 0.5)")
        ax.set_title("Combined right traction: u displacement")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(U_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line["x"], line["v_ref"], "-", label="analytical")
        ax.plot(line["x"], line["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, 0.5)")
        ax.set_title("Combined right traction: v displacement")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(V_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, result.sigma_xx, shading="auto")
        fig.colorbar(image, ax=ax, label="sigma_xx")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Combined right traction: numerical sigma_xx")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(SIGMA_XX_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, result.sigma_xy, shading="auto")
        fig.colorbar(image, ax=ax, label="sigma_xy")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Combined right traction: numerical sigma_xy")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(SIGMA_XY_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        u_relative = result.u - U_OFFSET
        v_relative = result.v - V_OFFSET
        displacement_magnitude = np.sqrt(u_relative**2 + v_relative**2)
        image = ax.pcolormesh(x, y, displacement_magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="relative displacement magnitude")
        ax.quiver(x, y, u_relative, v_relative, color="black", angles="xy", scale_units="xy", scale=0.25)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Combined right traction displacement vectors")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{U_LINE_PLOT_PATH.resolve()}")
        print(f"{V_LINE_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XX_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XY_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        print()
        print(f"Matplotlib was not available; plotting skipped: {exc}")


def main() -> None:
    material, eps_xx, gamma_xy, expected_sigma_yy = material_constants()
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Combined right-face traction verification")
    print("Boundary conditions:")
    print(f"  left:   fixed (u={U_OFFSET:.6e}, v={V_OFFSET:.6e})")
    print(f"  right:  traction (tx={RIGHT_TRACTION_X:.6e}, ty={RIGHT_TRACTION_Y:.6e})")
    print("  bottom: zero_gradient")
    print("  top:    zero_gradient")
    print()
    print("Analytical reference used only after solving:")
    print(f"  eps_xx = tx / (2*mu+lambda) = {eps_xx:.6e}")
    print(f"  gamma_xy = ty / mu = {gamma_xy:.6e}")
    print(f"  u_ref = {U_OFFSET:.6e} + eps_xx*x")
    print(f"  v_ref = {V_OFFSET:.6e} + gamma_xy*x")
    print(f"  sigma_xx = {RIGHT_TRACTION_X:.6e}")
    print(f"  sigma_xy = {RIGHT_TRACTION_Y:.6e}")
    print(f"  sigma_yy = {expected_sigma_yy:.6e}")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        boundary_conditions(),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    x, y = mesh.cell_centers()
    u_ref, v_ref = analytical_solution(x, y, eps_xx, gamma_xy)
    final = result.history[-1]

    max_u_error = float(np.max(np.abs(result.u - u_ref)))
    max_v_error = float(np.max(np.abs(result.v - v_ref)))
    l2_error = l2_displacement_error(mesh, result.u, result.v, eps_xx, gamma_xy)

    applied_force_x = RIGHT_TRACTION_X * H
    applied_force_y = RIGHT_TRACTION_Y * H
    reaction_x = -float(np.mean(result.sigma_xx[:, 0]) * H)
    reaction_y = -float(np.mean(result.sigma_xy[:, 0]) * H)
    rel_balance_x = abs(reaction_x + applied_force_x) / max(abs(applied_force_x), 1.0)
    rel_balance_y = abs(reaction_y + applied_force_y) / max(abs(applied_force_y), 1.0)

    print()
    print("Combined right-face traction summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_ref|: {max_u_error:.6e}")
    print(f"max |v-v_ref|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"mean sigma_xx: {np.mean(result.sigma_xx):.6e}")
    print(f"expected sigma_xx: {RIGHT_TRACTION_X:.6e}")
    print(f"mean sigma_xy: {np.mean(result.sigma_xy):.6e}")
    print(f"expected sigma_xy: {RIGHT_TRACTION_Y:.6e}")
    print(f"mean sigma_yy: {np.mean(result.sigma_yy):.6e}")
    print(f"expected sigma_yy: {expected_sigma_yy:.6e}")
    print(f"relative x-force balance error: {rel_balance_x:.6e}")
    print(f"relative y-force balance error: {rel_balance_y:.6e}")

    write_plots(mesh, result, eps_xx, gamma_xy)


if __name__ == "__main__":
    main()
