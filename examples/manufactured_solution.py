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


E = 1.0e5
NU = 0.3
A = 1.0e-3
B = -0.7e-3
LINE_Y = 0.5
LINE_PLOT_PATH = Path("manufactured_u_line_y05.png")
ERROR_PLOT_PATH = Path("manufactured_u_error_y05.png")
CSV_FALLBACK_PATH = Path("manufactured_u_line_y05.csv")


def exact_displacement(x: float | np.ndarray, y: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    return A * x**2 * y, B * x * y**2


def manufactured_body_force(material: Material):
    mu = material.mu
    lam = material.lam

    def body_force(x: float, y: float) -> tuple[float, float]:
        fx = -2.0 * y * ((2.0 * mu + lam) * A + (lam + mu) * B)
        fy = -2.0 * x * ((lam + mu) * A + (2.0 * mu + lam) * B)
        return fx, fy

    return body_force


def exact_dirichlet_bcs() -> list[BoundaryCondition]:
    return [
        BoundaryCondition("left", "fixed", exact_displacement),
        BoundaryCondition("right", "fixed", exact_displacement),
        BoundaryCondition("bottom", "fixed", exact_displacement),
        BoundaryCondition("top", "fixed", exact_displacement),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray) -> float:
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def solve_manufactured_case(N: int):
    mesh = CartesianMesh2D(nx=N, ny=N, lx=1.0, ly=1.0)
    material = Material(E=E, nu=NU)
    options = SolverOptions(
        max_outer_iterations=500,
        tolerance=1.0e-10,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
    )
    solver = SegregatedElasticitySolver2D(
        mesh,
        material,
        exact_dirichlet_bcs(),
        body_force=manufactured_body_force(material),
        options=options,
    )
    result = solver.solve()
    error = l2_displacement_error(mesh, result.u, result.v)
    return mesh, result, error


def interpolate_u_line_at_y(mesh: CartesianMesh2D, u: np.ndarray, y_line: float) -> dict[str, np.ndarray]:
    """Interpolate the cell-centred u field to a horizontal line."""

    if not (0.0 <= y_line <= mesh.ly):
        raise ValueError("y_line must lie inside the domain.")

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
        u_num = u[lower, :].copy()
    else:
        u_num = (1.0 - weight) * u[lower, :] + weight * u[upper, :]

    y_values = np.full(mesh.nx, y_line, dtype=float)
    u_exact, _ = exact_displacement(x_centers, y_values)
    error_u = u_num - u_exact
    return {
        "x": x_centers,
        "y": y_values,
        "u_num": u_num,
        "u_exact": np.asarray(u_exact, dtype=float),
        "error_u": error_u,
    }


def save_line_cut_csv(line_data: dict[str, np.ndarray], path: Path = CSV_FALLBACK_PATH) -> None:
    table = np.column_stack(
        [
            line_data["x"],
            line_data["y"],
            line_data["u_num"],
            line_data["u_exact"],
            line_data["error_u"],
        ]
    )
    np.savetxt(
        path,
        table,
        delimiter=",",
        header="x,y,u_num,u_exact,error_u",
        comments="",
    )


def write_line_cut_outputs(mesh: CartesianMesh2D, result) -> None:
    line_data = interpolate_u_line_at_y(mesh, result.u, LINE_Y)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["u_exact"], "-", label="analytical")
        ax.plot(line_data["x"], line_data["u_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, 0.5)")
        ax.set_title("Manufactured solution: u displacement along y = 0.5")
        ax.legend()
        fig.tight_layout()
        fig.savefig(LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["error_u"], "o-", markersize=4)
        ax.set_xlabel("x")
        ax.set_ylabel("u_num - u_exact")
        ax.set_title("Pointwise error in u along y = 0.5")
        fig.tight_layout()
        fig.savefig(ERROR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Line-cut plots written")
        print(f"{LINE_PLOT_PATH.resolve()}")
        print(f"{ERROR_PLOT_PATH.resolve()}")
    except Exception as exc:
        save_line_cut_csv(line_data)
        print()
        print("Matplotlib was not available; line-cut CSV written instead")
        print(f"{CSV_FALLBACK_PATH.resolve()}")
        print(f"plotting fallback reason: {exc}")


def print_linear_patch_check() -> None:
    mesh = CartesianMesh2D(nx=16, ny=16, lx=1.0, ly=1.0)
    material = Material(E=E, nu=NU)
    a1, a2 = 1.0e-3, -2.0e-4
    b1, b2 = 3.0e-4, -4.0e-4

    def exact_linear(x: float | np.ndarray, y: float | np.ndarray):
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
    max_error = float(max(np.max(np.abs(result.u - u_exact)), np.max(np.abs(result.v - v_exact))))

    print("Linear displacement patch check")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"max displacement error: {max_error:.6e}")


def print_manufactured_table():
    print()
    print("Quadratic manufactured-solution verification")
    print(f"E={E:.6e}, nu={NU:.6e}, A={A:.6e}, B={B:.6e}")
    print(
        f"{'N':>6} {'cells':>10} {'outer_iterations':>18} "
        f"{'final_residual':>16} {'L2_error':>14} {'observed_order':>16}"
    )

    previous_error: float | None = None
    final_solution = None
    for N in [8, 16, 32, 64]:
        mesh, result, error = solve_manufactured_case(N)
        final_residual = float(result.history[-1]["max"])
        if previous_error is None:
            order_text = "---"
        else:
            order = math.log(previous_error / error) / math.log(2.0)
            order_text = f"{order:.6f}"

        print(
            f"{N:6d} {mesh.n_cells:10d} {result.iterations:18d} "
            f"{final_residual:16.6e} {error:14.6e} {order_text:>16}"
        )
        previous_error = error
        final_solution = (mesh, result, error)

    return final_solution


def main() -> None:
    print_linear_patch_check()
    mesh, result, _ = print_manufactured_table()
    write_line_cut_outputs(mesh, result)


if __name__ == "__main__":
    main()
