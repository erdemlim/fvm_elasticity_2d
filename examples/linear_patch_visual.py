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
LINE_Y = 0.5 * H

# Visually clear linear displacement field.  The gradients are constant, so the
# exact strain and stress should also be constant over the domain.
A1 = 8.0e-2
A2 = 4.0e-2
B1 = -3.0e-2
B2 = 5.0e-2

CONVERGENCE_PLOT_PATH = Path("linear_patch_convergence.png")
U_LINE_PLOT_PATH = Path("linear_patch_u_line_y05.png")
V_LINE_PLOT_PATH = Path("linear_patch_v_line_y05.png")
ERROR_FIELD_PLOT_PATH = Path("linear_patch_displacement_error.png")
VECTOR_PLOT_PATH = Path("linear_patch_displacement_vectors.png")
CSV_FALLBACK_PATH = Path("linear_patch_line_y05.csv")


def exact_displacement(x: float | np.ndarray, y: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return the exact linear displacement field."""

    return A1 * x + A2 * y, B1 * x + B2 * y


def exact_dirichlet_bcs() -> list[BoundaryCondition]:
    """Prescribe the exact linear field on all four boundaries."""

    return [
        BoundaryCondition("left", "fixed", exact_displacement),
        BoundaryCondition("right", "fixed", exact_displacement),
        BoundaryCondition("bottom", "fixed", exact_displacement),
        BoundaryCondition("top", "fixed", exact_displacement),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray) -> float:
    """Compute the domain-normalized L2 displacement error."""

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def line_cut_at_y(mesh: CartesianMesh2D, result, y_line: float = LINE_Y) -> dict[str, np.ndarray]:
    """Interpolate numerical displacement to a horizontal line cut."""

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
        v_num = result.v[lower, :].copy()
    else:
        u_num = (1.0 - weight) * result.u[lower, :] + weight * result.u[upper, :]
        v_num = (1.0 - weight) * result.v[lower, :] + weight * result.v[upper, :]

    y_values = np.full(mesh.nx, y_line, dtype=float)
    u_exact, v_exact = exact_displacement(x_centers, y_values)
    return {
        "x": x_centers,
        "y": y_values,
        "u_num": u_num,
        "v_num": v_num,
        "u_exact": np.asarray(u_exact, dtype=float),
        "v_exact": np.asarray(v_exact, dtype=float),
        "u_error": u_num - u_exact,
        "v_error": v_num - v_exact,
    }


def save_line_cut_csv(line_data: dict[str, np.ndarray], path: Path = CSV_FALLBACK_PATH) -> None:
    """Write line-cut data if matplotlib is unavailable."""

    table = np.column_stack(
        [
            line_data["x"],
            line_data["y"],
            line_data["u_num"],
            line_data["u_exact"],
            line_data["u_error"],
            line_data["v_num"],
            line_data["v_exact"],
            line_data["v_error"],
        ]
    )
    np.savetxt(
        path,
        table,
        delimiter=",",
        header="x,y,u_num,u_exact,u_error,v_num,v_exact,v_error",
        comments="",
    )


def write_plots(mesh: CartesianMesh2D, result) -> None:
    """Save convergence, line-cut, error-field, and vector-field plots."""

    line_data = line_cut_at_y(mesh, result)
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y)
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
        ax.set_title("Linear patch convergence history")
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
        ax.set_title("Linear patch: u displacement along y = 0.5")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(U_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["v_exact"], "-", label="analytical")
        ax.plot(line_data["x"], line_data["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, 0.5)")
        ax.set_title("Linear patch: v displacement along y = 0.5")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(V_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, error_magnitude, shading="auto")
        fig.colorbar(image, ax=ax, label="displacement error magnitude")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Linear patch displacement error magnitude")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(ERROR_FIELD_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        image = ax.pcolormesh(x, y, displacement_magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="displacement magnitude")
        ax.quiver(x, y, result.u, result.v, color="black", angles="xy", scale_units="xy", scale=1.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Linear patch displacement vectors")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{U_LINE_PLOT_PATH.resolve()}")
        print(f"{V_LINE_PLOT_PATH.resolve()}")
        print(f"{ERROR_FIELD_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        save_line_cut_csv(line_data)
        print()
        print("Matplotlib was not available; line-cut CSV written instead")
        print(f"{CSV_FALLBACK_PATH.resolve()}")
        print(f"plotting fallback reason: {exc}")


def main() -> None:
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    material = Material(E=1.0e5, nu=0.3)
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Visual linear patch verification")
    print(f"u_exact = {A1:.6e} * x + {A2:.6e} * y")
    print(f"v_exact = {B1:.6e} * x + {B2:.6e} * y")
    print("body force = (0, 0)")
    print("all boundaries fixed to the exact linear field")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        exact_dirichlet_bcs(),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y)
    max_u_error = float(np.max(np.abs(result.u - u_exact)))
    max_v_error = float(np.max(np.abs(result.v - v_exact)))
    l2_error = l2_displacement_error(mesh, result.u, result.v)
    final = result.history[-1]

    print()
    print("Visual linear patch summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_exact|: {max_u_error:.6e}")
    print(f"max |v-v_exact|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"sigma_xx range: {np.min(result.sigma_xx):.6e}, {np.max(result.sigma_xx):.6e}")
    print(f"sigma_yy range: {np.min(result.sigma_yy):.6e}, {np.max(result.sigma_yy):.6e}")
    print(f"sigma_xy range: {np.min(result.sigma_xy):.6e}, {np.max(result.sigma_xy):.6e}")

    write_plots(mesh, result)


if __name__ == "__main__":
    main()
