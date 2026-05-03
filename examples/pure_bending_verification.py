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


L = 4.0
H = 1.0
E = 1.0e5
NU = 0.3
KAPPA = 1.0e-3
CENTERLINE_Y = 0.5 * H

CENTERLINE_PLOT_PATH = Path("pure_bending_centerline_v.png")
CENTERLINE_ERROR_PLOT_PATH = Path("pure_bending_centerline_v_error.png")
CENTERLINE_CSV_PATH = Path("pure_bending_centerline_v.csv")


def material_constants() -> tuple[Material, float, float, float]:
    material = Material(E=E, nu=NU)
    mu = material.mu
    lam = material.lam
    beta = lam / (2.0 * mu + lam)
    cb = (2.0 * mu + lam) - lam * lam / (2.0 * mu + lam)
    return material, beta, cb, lam


def exact_displacement(
    x: float | np.ndarray,
    y: float | np.ndarray,
    beta: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    eta = y - 0.5 * H
    u = -KAPPA * x * eta
    v = 0.5 * KAPPA * (x * x + beta * eta * eta)
    return u, v


def exact_sigma_xx(y: float | np.ndarray, cb: float) -> float | np.ndarray:
    eta = y - 0.5 * H
    return -cb * KAPPA * eta


def boundary_conditions(beta: float, cb: float) -> list[BoundaryCondition]:
    def left_displacement(x: float, y: float) -> tuple[float, float]:
        u, v = exact_displacement(x, y, beta)
        return float(u), float(v)

    def right_traction(x: float, y: float) -> tuple[float, float]:
        return -float(exact_sigma_xx(y, cb)), 0.0

    return [
        BoundaryCondition("left", "fixed", left_displacement),
        BoundaryCondition("right", "traction", right_traction),
        BoundaryCondition("bottom", "traction", (0.0, 0.0)),
        BoundaryCondition("top", "traction", (0.0, 0.0)),
    ]


def l2_displacement_error(mesh: CartesianMesh2D, u: np.ndarray, v: np.ndarray, beta: float) -> float:
    x, y = mesh.cell_centers()
    u_exact, v_exact = exact_displacement(x, y, beta)
    squared_error = (u - u_exact) ** 2 + (v - v_exact) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    return float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))


def solve_case(nx: int, ny: int):
    material, beta, cb, _ = material_constants()
    mesh = CartesianMesh2D(nx=nx, ny=ny, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=500,
        tolerance=1.0e-10,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
    )
    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        boundary_conditions(beta, cb),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()
    error = l2_displacement_error(mesh, result.u, result.v, beta)
    return mesh, result, error, beta, cb


def interpolate_centerline_v(mesh: CartesianMesh2D, v: np.ndarray, beta: float) -> dict[str, np.ndarray]:
    x_centers = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y_centers = (np.arange(mesh.ny) + 0.5) * mesh.dy
    upper = int(np.searchsorted(y_centers, CENTERLINE_Y))

    if upper == 0:
        lower = upper = 0
        weight = 0.0
    elif upper >= mesh.ny:
        lower = upper = mesh.ny - 1
        weight = 0.0
    else:
        lower = upper - 1
        weight = float((CENTERLINE_Y - y_centers[lower]) / (y_centers[upper] - y_centers[lower]))

    if lower == upper:
        v_num = v[lower, :].copy()
    else:
        v_num = (1.0 - weight) * v[lower, :] + weight * v[upper, :]

    y_values = np.full(mesh.nx, CENTERLINE_Y)
    _, v_exact = exact_displacement(x_centers, y_values, beta)
    error_v = v_num - v_exact
    return {
        "x": x_centers,
        "y": y_values,
        "v_num": v_num,
        "v_exact": np.asarray(v_exact, dtype=float),
        "error_v": error_v,
    }


def write_centerline_csv(line_data: dict[str, np.ndarray], path: Path = CENTERLINE_CSV_PATH) -> None:
    table = np.column_stack(
        [
            line_data["x"],
            line_data["y"],
            line_data["v_num"],
            line_data["v_exact"],
            line_data["error_v"],
        ]
    )
    np.savetxt(
        path,
        table,
        delimiter=",",
        header="x,y,v_num,v_exact,error_v",
        comments="",
    )


def write_centerline_outputs(mesh: CartesianMesh2D, result, beta: float) -> None:
    line_data = interpolate_centerline_v(mesh, result.v, beta)
    write_centerline_csv(line_data)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["v_exact"], "-", label="exact")
        ax.plot(line_data["x"], line_data["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, H/2)")
        ax.set_title("Pure bending: v displacement along y = H/2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CENTERLINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.plot(line_data["x"], line_data["error_v"], "o-", markersize=4)
        ax.set_xlabel("x")
        ax.set_ylabel("v_num - v_exact")
        ax.set_title("Pointwise error in v along y = H/2")
        fig.tight_layout()
        fig.savefig(CENTERLINE_ERROR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Centerline outputs written")
        print(f"{CENTERLINE_PLOT_PATH.resolve()}")
        print(f"{CENTERLINE_ERROR_PLOT_PATH.resolve()}")
        print(f"{CENTERLINE_CSV_PATH.resolve()}")
    except Exception as exc:
        print()
        print("Matplotlib was not available; centerline CSV written")
        print(f"{CENTERLINE_CSV_PATH.resolve()}")
        print(f"plotting fallback reason: {exc}")


def print_centerline_comparison(mesh: CartesianMesh2D, result, beta: float) -> None:
    line_data = interpolate_centerline_v(mesh, result.v, beta)
    sample_indices = [0, mesh.nx // 2, mesh.nx - 1]
    print()
    print("Centerline v comparison at y=H/2")
    print(f"{'x':>12} {'v_exact':>14} {'v_num':>14} {'error':>14}")
    for idx in sample_indices:
        print(
            f"{line_data['x'][idx]:12.6e} "
            f"{line_data['v_exact'][idx]:14.6e} "
            f"{line_data['v_num'][idx]:14.6e} "
            f"{line_data['error_v'][idx]:14.6e}"
        )


def print_verification_table() -> tuple[CartesianMesh2D, object, float]:
    material, beta, cb, lam = material_constants()
    print("Pure bending physical verification")
    print(f"L={L:.6e}, H={H:.6e}, E={E:.6e}, nu={NU:.6e}, kappa={KAPPA:.6e}")
    print(f"mu={material.mu:.6e}, lambda={lam:.6e}, beta={beta:.6e}, Cb={cb:.6e}")
    print(
        f"{'Nx':>6} {'Ny':>6} {'cells':>10} {'outer_iterations':>18} "
        f"{'final_residual':>16} {'L2_error':>14} {'observed_order':>16}"
    )

    previous_error: float | None = None
    final_solution = None
    for nx, ny in [(32, 8), (64, 16)]:
        mesh, result, error, beta, _ = solve_case(nx, ny)
        final_residual = float(result.history[-1]["max"])
        if previous_error is None:
            order_text = "---"
        else:
            order = math.log(previous_error / error) / math.log(2.0)
            order_text = f"{order:.6f}"

        print(
            f"{nx:6d} {ny:6d} {mesh.n_cells:10d} {result.iterations:18d} "
            f"{final_residual:16.6e} {error:14.6e} {order_text:>16}"
        )
        previous_error = error
        final_solution = (mesh, result, beta)

    assert final_solution is not None
    mesh, result, beta = final_solution
    print_centerline_comparison(mesh, result, beta)
    return mesh, result, beta


def main() -> None:
    mesh, result, beta = print_verification_table()
    write_centerline_outputs(mesh, result, beta)


if __name__ == "__main__":
    main()
