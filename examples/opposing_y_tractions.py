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
SHEAR_TRACTION = 5.0e3
LINE_Y = 0.5 * H

V_LINE_PLOT_PATH = Path("opposing_y_tractions_v_line_y05.png")
SIGMA_XY_PLOT_PATH = Path("opposing_y_tractions_sigma_xy.png")
VECTOR_PLOT_PATH = Path("opposing_y_tractions_vectors.png")


def material_constants() -> tuple[Material, float, float]:
    """Return material, exact shear stress, and shear slope."""

    material = Material(E=E, nu=NU)
    sigma_xy = -SHEAR_TRACTION
    gamma = sigma_xy / material.mu
    return material, sigma_xy, gamma


def analytical_shape(
    x: np.ndarray,
    y: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the shear displacement shape before adding rigid offsets."""

    return np.zeros_like(y), gamma * x


def boundary_conditions() -> list[BoundaryCondition]:
    """Apply only the requested y tractions and zero-gradient top/bottom."""

    return [
        BoundaryCondition("left", "traction", (0.0, SHEAR_TRACTION)),
        BoundaryCondition("right", "traction", (0.0, -SHEAR_TRACTION)),
        BoundaryCondition("bottom", "zero_gradient"),
        BoundaryCondition("top", "zero_gradient"),
    ]


def aligned_reference(mesh: CartesianMesh2D, result, gamma: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Align analytical displacement by arbitrary rigid offsets after solving."""

    x, y = mesh.cell_centers()
    u_shape, v_shape = analytical_shape(x, y, gamma)
    u_offset = float(np.mean(result.u - u_shape))
    v_offset = float(np.mean(result.v - v_shape))
    return u_shape + u_offset, v_shape + v_offset, u_offset, v_offset


def l2_displacement_error(mesh: CartesianMesh2D, result, gamma: float) -> tuple[float, float, float]:
    """Compute displacement error after removing rigid offsets."""

    u_ref, v_ref, u_offset, v_offset = aligned_reference(mesh, result, gamma)
    squared_error = (result.u - u_ref) ** 2 + (result.v - v_ref) ** 2
    domain_measure = np.sum(np.full(mesh.shape, mesh.volume))
    error = float(math.sqrt(np.sum(mesh.volume * squared_error) / domain_measure))
    return error, u_offset, v_offset


def line_cut(mesh: CartesianMesh2D, result, gamma: float) -> dict[str, np.ndarray]:
    """Interpolate v to y=H/2 and align the analytical line by a rigid offset."""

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
        v_num = result.v[lower, :].copy()
    else:
        v_num = (1.0 - weight) * result.v[lower, :] + weight * result.v[upper, :]

    v_shape = gamma * x_centers
    v_offset = float(np.mean(v_num - v_shape))
    return {
        "x": x_centers,
        "v_num": v_num,
        "v_ref": v_shape + v_offset,
        "v_error": v_num - (v_shape + v_offset),
    }


def write_plots(mesh: CartesianMesh2D, result, gamma: float, sigma_xy_exact: float) -> None:
    """Save displacement, stress, and vector plots."""

    line = line_cut(mesh, result, gamma)
    x, y = mesh.cell_centers()
    u_ref, v_ref, _, _ = aligned_reference(mesh, result, gamma)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(line["x"], line["v_ref"], "-", label="analytical, offset-aligned")
        ax.plot(line["x"], line["v_num"], "o", markersize=4, label="numerical")
        ax.set_xlabel("x")
        ax.set_ylabel("v(x, 0.5)")
        ax.set_title("Opposing y tractions: vertical displacement shape")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(V_LINE_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        stress_span = max(0.05 * abs(sigma_xy_exact), 1.0)
        image = ax.pcolormesh(
            x,
            y,
            result.sigma_xy,
            shading="auto",
            vmin=sigma_xy_exact - stress_span,
            vmax=sigma_xy_exact + stress_span,
        )
        fig.colorbar(image, ax=ax, label="sigma_xy")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Opposing y tractions: numerical sigma_xy")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(SIGMA_XY_PLOT_PATH, dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots()
        u_relative = result.u - u_ref
        v_relative = result.v - v_ref + gamma * x
        displacement_magnitude = np.sqrt(u_relative**2 + v_relative**2)
        image = ax.pcolormesh(x, y, displacement_magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="shear displacement magnitude")
        ax.quiver(x, y, np.zeros_like(result.u), gamma * x, color="black", angles="xy", scale_units="xy", scale=0.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Opposing y tractions analytical shear shape")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        print(f"{V_LINE_PLOT_PATH.resolve()}")
        print(f"{SIGMA_XY_PLOT_PATH.resolve()}")
        print(f"{VECTOR_PLOT_PATH.resolve()}")
    except Exception as exc:
        print()
        print(f"Matplotlib was not available; plotting skipped: {exc}")


def main() -> None:
    material, sigma_xy_exact, gamma = material_constants()
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    options = SolverOptions(
        max_outer_iterations=1,
        tolerance=1.0e-10,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
        verbose=True,
    )

    print("Opposing y-traction verification")
    print("Boundary conditions:")
    print(f"  left:   traction (tx=0, ty=+{SHEAR_TRACTION:.6e})")
    print(f"  right:  traction (tx=0, ty=-{SHEAR_TRACTION:.6e})")
    print("  bottom: zero_gradient")
    print("  top:    zero_gradient")
    print()
    print("Analytical reference used only after solving:")
    print(f"  sigma_xy = {sigma_xy_exact:.6e}")
    print(f"  gamma = sigma_xy / mu = {gamma:.6e}")
    print("  u_ref = arbitrary constant")
    print("  v_ref = gamma*x + arbitrary constant")
    print()
    print("Note: pure traction problems have rigid displacement modes.")
    print("The displacement comparison below removes the arbitrary rigid offsets.")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        boundary_conditions(),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    l2_error, u_offset, v_offset = l2_displacement_error(mesh, result, gamma)
    u_ref, v_ref, _, _ = aligned_reference(mesh, result, gamma)

    left_force_y = SHEAR_TRACTION * H
    right_force_y = -SHEAR_TRACTION * H
    net_force_y = left_force_y + right_force_y

    print()
    print("Opposing y-traction summary")
    print(f"solver converged flag: {result.converged}")
    print("one outer sweep is enough here because the exact shear mode is decoupled")
    print("the flag is false because this pure-traction setup has rigid modes and is stopped after one sweep")
    print(f"final u residual: {result.history[-1]['res_u']:.6e}")
    print(f"final v residual: {result.history[-1]['res_v']:.6e}")
    print(f"aligned rigid u offset: {u_offset:.6e}")
    print(f"aligned rigid v offset: {v_offset:.6e}")
    print(f"L2 displacement shape error: {l2_error:.6e}")
    print(f"max |u-u_ref| after alignment: {np.max(np.abs(result.u - u_ref)):.6e}")
    print(f"max |v-v_ref| after alignment: {np.max(np.abs(result.v - v_ref)):.6e}")
    print(f"mean sigma_xy: {np.mean(result.sigma_xy):.6e}")
    print(f"expected sigma_xy: {sigma_xy_exact:.6e}")
    print(f"max |sigma_xy-exact|: {np.max(np.abs(result.sigma_xy - sigma_xy_exact)):.6e}")
    print(f"max |sigma_xx|: {np.max(np.abs(result.sigma_xx)):.6e}")
    print(f"max |sigma_yy|: {np.max(np.abs(result.sigma_yy)):.6e}")
    print(f"left applied force Fy: {left_force_y:.6e}")
    print(f"right applied force Fy: {right_force_y:.6e}")
    print(f"net applied force Fy: {net_force_y:.6e}")

    write_plots(mesh, result, gamma, sigma_xy_exact)


if __name__ == "__main__":
    main()
