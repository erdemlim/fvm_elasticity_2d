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


U0 = 1.0
V0 = -2.0
LINE_Y = 0.5

CONVERGENCE_PLOT_PATH = Path("constant_displacement_convergence.png")
U_LINE_PLOT_PATH = Path("constant_displacement_u_line_y05.png")
V_LINE_PLOT_PATH = Path("constant_displacement_v_line_y05.png")
U_ERROR_PLOT_PATH = Path("constant_displacement_u_error_y05.png")
V_ERROR_PLOT_PATH = Path("constant_displacement_v_error_y05.png")
CSV_FALLBACK_PATH = Path("constant_displacement_line_y05.csv")


def exact_displacement(x: float | np.ndarray, y: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return the exact constant displacement field."""

    return np.zeros_like(x, dtype=float) + U0, np.zeros_like(y, dtype=float) + V0


def exact_dirichlet_bcs() -> list[BoundaryCondition]:
    """Fix every boundary to the exact constant displacement."""

    return [
        BoundaryCondition("left", "fixed", exact_displacement),
        BoundaryCondition("right", "fixed", exact_displacement),
        BoundaryCondition("bottom", "fixed", exact_displacement),
        BoundaryCondition("top", "fixed", exact_displacement),
    ]


def displacement_l2_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray) -> float:
    """Compute the domain-normalized L2 displacement error."""

    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def line_cut_at_y(mesh: CartesianMesh2D, result, y_line: float = LINE_Y) -> dict[str, np.ndarray]:
    """Interpolate numerical fields to a horizontal line for plotting."""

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
    """Write line-cut data when plotting is unavailable."""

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
    """Save convergence and exact-vs-numerical line-cut plots."""

    line_data = line_cut_at_y(mesh, result)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        history = result.history
        iterations = np.array([entry["iteration"] for entry in history], dtype=int)
        du_norm = np.array([entry["du_norm"] for entry in history], dtype=float)
        dv_norm = np.array([entry["dv_norm"] for entry in history], dtype=float)
        res_u = np.array([entry["res_u"] for entry in history], dtype=float)
        res_v = np.array([entry["res_v"] for entry in history], dtype=float)

        fig, ax = plt.subplots()
        ax.semilogy(iterations, du_norm, "o-", label="du_norm")
        ax.semilogy(iterations, dv_norm, "s-", label="dv_norm")
        ax.semilogy(iterations, res_u, "^-", label="res_u")
        ax.semilogy(iterations, res_v, "v-", label="res_v")
        ax.set_xlabel("outer iteration")
        ax.set_ylabel("convergence measure")
        ax.set_title("Constant displacement convergence history")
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
        ax.set_title("Constant displacement: u along y = 0.5")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.legend()
        fig.tight_layout()
        fig.savefig(U_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["v_exact"], "-", label="analytical")
        ax.plot(line_data["x"], line_data["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, 0.5)")
        ax.set_title("Constant displacement: v along y = 0.5")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.legend()
        fig.tight_layout()
        fig.savefig(V_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["u_error"], "o-", markersize=4)
        ax.set_xlabel("x")
        ax.set_ylabel("u_num - u_exact")
        ax.set_title("Constant displacement: u error along y = 0.5")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(U_ERROR_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["v_error"], "o-", markersize=4)
        ax.set_xlabel("x")
        ax.set_ylabel("v_num - v_exact")
        ax.set_title("Constant displacement: v error along y = 0.5")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(V_ERROR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{CONVERGENCE_PLOT_PATH.resolve()}")
        print(f"{U_LINE_PLOT_PATH.resolve()}")
        print(f"{V_LINE_PLOT_PATH.resolve()}")
        print(f"{U_ERROR_PLOT_PATH.resolve()}")
        print(f"{V_ERROR_PLOT_PATH.resolve()}")
    except Exception as exc:
        save_line_cut_csv(line_data)
        print()
        print("Matplotlib was not available; line-cut CSV written instead")
        print(f"{CSV_FALLBACK_PATH.resolve()}")
        print(f"plotting fallback reason: {exc}")


def main() -> None:
    mesh = CartesianMesh2D(nx=24, ny=12, lx=1.0, ly=1.0)
    material = Material(E=1.0e5, nu=0.3)
    options = SolverOptions(
        max_outer_iterations=100,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
    )

    print("Constant displacement verification")
    print(f"exact u = {U0:.6e}")
    print(f"exact v = {V0:.6e}")
    print("body force = (0, 0)")
    print("all boundaries fixed to the exact displacement")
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
    l2_error = displacement_l2_error(mesh, result.u, result.v)
    final = result.history[-1]

    print()
    print("Constant displacement summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max measure: {final['max']:.6e}")
    print(f"max |u-u_exact|: {max_u_error:.6e}")
    print(f"max |v-v_exact|: {max_v_error:.6e}")
    print(f"L2 displacement error: {l2_error:.6e}")
    print(f"sigma_xx max abs: {np.max(np.abs(result.sigma_xx)):.6e}")
    print(f"sigma_yy max abs: {np.max(np.abs(result.sigma_yy)):.6e}")
    print(f"sigma_xy max abs: {np.max(np.abs(result.sigma_xy)):.6e}")

    write_plots(mesh, result)


if __name__ == "__main__":
    main()
