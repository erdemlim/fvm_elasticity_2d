from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvm_elasticity_2d import (  # noqa: E402
    BoundaryCondition,
    CartesianMesh2D,
    ElasticityResult,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
)


L = 2.0
H = 1.0
NX = 40
NY = 20
E = 1.0e5
NU = 0.3
RIGHT_TRACTION_Y = 5.0e3
TOP_TRACTION_Y = -1.0e3

CONVERGENCE_PLOT_PATH = Path("mixed_right_top_convergence.png")
V_PLOT_PATH = Path("mixed_right_top_v_displacement.png")
SIGMA_XX_PLOT_PATH = Path("mixed_right_top_sigma_xx.png")
SIGMA_XY_PLOT_PATH = Path("mixed_right_top_sigma_xy.png")
SIGMA_VM_PLOT_PATH = Path("mixed_right_top_sigma_vm.png")
VECTOR_PLOT_PATH = Path("mixed_right_top_vectors.png")


def make_boundary_conditions() -> list[BoundaryCondition]:
    """Define the requested fixed, symmetry, and traction boundaries."""

    return [
        BoundaryCondition("left", "fixed", (0.0, 0.0)),
        BoundaryCondition("right", "traction", (0.0, RIGHT_TRACTION_Y)),
        BoundaryCondition("top", "traction", (0.0, TOP_TRACTION_Y)),
        BoundaryCondition("bottom", "symmetry_y"),
    ]


def applied_load_resultants(mesh: CartesianMesh2D) -> dict[str, float]:
    """Return analytical force and moment resultants from the applied tractions."""

    right_fy = RIGHT_TRACTION_Y * mesh.ly
    top_fy = TOP_TRACTION_Y * mesh.lx
    right_mz = mesh.lx * right_fy

    top_mz = 0.0
    top_face_force = TOP_TRACTION_Y * mesh.dx
    for i in range(mesh.nx):
        x_face = (i + 0.5) * mesh.dx
        top_mz += x_face * top_face_force

    return {
        "right_fy": right_fy,
        "top_fy": top_fy,
        "total_fx": 0.0,
        "total_fy": right_fy + top_fy,
        "right_mz": right_mz,
        "top_mz": float(top_mz),
        "total_mz": float(right_mz + top_mz),
    }


def support_reactions(
    mesh: CartesianMesh2D,
    material: Material,
    result: ElasticityResult,
) -> dict[str, float]:
    """Estimate support reactions from the same Dirichlet coefficients used by assembly."""

    left_y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    bottom_x = (np.arange(mesh.nx) + 0.5) * mesh.dx

    left_coeff_u = (2.0 * material.mu + material.lam) * mesh.dy / (0.5 * mesh.dx)
    left_coeff_v = material.mu * mesh.dy / (0.5 * mesh.dx)
    bottom_coeff_v = (2.0 * material.mu + material.lam) * mesh.dx / (0.5 * mesh.dy)

    left_fx = left_coeff_u * (0.0 - result.u[:, 0])
    left_fy = left_coeff_v * (0.0 - result.v[:, 0])
    bottom_fy = bottom_coeff_v * (0.0 - result.v[0, :])

    left_mz = float(np.sum(-left_y * left_fx))
    bottom_mz = float(np.sum(bottom_x * bottom_fy))

    return {
        "left_fx": float(np.sum(left_fx)),
        "left_fy": float(np.sum(left_fy)),
        "bottom_fy": float(np.sum(bottom_fy)),
        "total_fx": float(np.sum(left_fx)),
        "total_fy": float(np.sum(left_fy) + np.sum(bottom_fy)),
        "left_mz": left_mz,
        "bottom_mz": bottom_mz,
        "total_mz": float(left_mz + bottom_mz),
    }


def print_summary(mesh: CartesianMesh2D, material: Material, result: ElasticityResult) -> None:
    """Print convergence, stress, force-balance, and moment-balance diagnostics."""

    applied = applied_load_resultants(mesh)
    supports = support_reactions(mesh, material, result)
    final = result.history[-1]

    force_scale_y = max(abs(applied["total_fy"]), 1.0)
    moment_scale = max(abs(applied["total_mz"]), 1.0)
    force_balance_y = applied["total_fy"] + supports["total_fy"]
    moment_balance = applied["total_mz"] + supports["total_mz"]

    print()
    print("Mixed right/top traction summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"final max convergence measure: {final['max']:.6e}")
    print(f"mean right-face v: {np.mean(result.v[:, -1]):.6e}")
    print(f"max displacement magnitude: {np.max(np.sqrt(result.u**2 + result.v**2)):.6e}")
    print()
    print("Stress ranges")
    print(f"sigma_xx min/max: {np.min(result.sigma_xx):.6e}, {np.max(result.sigma_xx):.6e}")
    print(f"sigma_yy min/max: {np.min(result.sigma_yy):.6e}, {np.max(result.sigma_yy):.6e}")
    print(f"sigma_xy min/max: {np.min(result.sigma_xy):.6e}, {np.max(result.sigma_xy):.6e}")
    print(f"von Mises min/max: {np.min(result.sigma_vm):.6e}, {np.max(result.sigma_vm):.6e}")
    print()
    print("Analytical applied load resultants")
    print(f"right-face force Fy: {applied['right_fy']:.6e}")
    print(f"top-face force Fy: {applied['top_fy']:.6e}")
    print(f"total applied Fy: {applied['total_fy']:.6e}")
    print(f"right-face moment Mz about origin: {applied['right_mz']:.6e}")
    print(f"top-face moment Mz about origin: {applied['top_mz']:.6e}")
    print(f"total applied moment Mz about origin: {applied['total_mz']:.6e}")
    print()
    print("Required support resultants from statics")
    print(f"required support Fy: {-applied['total_fy']:.6e}")
    print(f"required support moment Mz: {-applied['total_mz']:.6e}")
    print()
    print("Rough support estimates from current Dirichlet terms")
    print("These are diagnostic estimates, not a full traction reconstruction.")
    print(f"left reaction Fx: {supports['left_fx']:.6e}")
    print(f"left reaction Fy: {supports['left_fy']:.6e}")
    print(f"bottom symmetry reaction Fy: {supports['bottom_fy']:.6e}")
    print(f"total support Fy: {supports['total_fy']:.6e}")
    print(f"left support moment Mz: {supports['left_mz']:.6e}")
    print(f"bottom support moment Mz: {supports['bottom_mz']:.6e}")
    print(f"total support moment Mz: {supports['total_mz']:.6e}")
    print()
    print("Rough balance using the diagnostic support estimate")
    print(f"applied + support Fy: {force_balance_y:.6e}")
    print(f"relative Fy balance error: {abs(force_balance_y) / force_scale_y:.6e}")
    print(f"applied + support Mz: {moment_balance:.6e}")
    print(f"relative Mz balance error: {abs(moment_balance) / moment_scale:.6e}")


def write_plots(mesh: CartesianMesh2D, result: ElasticityResult) -> None:
    """Save convergence, displacement, stress, and vector plots."""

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
        ax.set_title("Mixed right/top traction convergence")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(CONVERGENCE_PLOT_PATH, dpi=200)
        plt.close(fig)

        for path, field, label, title in [
            (V_PLOT_PATH, result.v, "v", "Vertical displacement"),
            (SIGMA_XX_PLOT_PATH, result.sigma_xx, "sigma_xx", "Normal stress sigma_xx"),
            (SIGMA_XY_PLOT_PATH, result.sigma_xy, "sigma_xy", "Shear stress sigma_xy"),
            (SIGMA_VM_PLOT_PATH, result.sigma_vm, "von Mises", "Von Mises stress"),
        ]:
            fig, ax = plt.subplots()
            image = ax.pcolormesh(x, y, field, shading="auto")
            fig.colorbar(image, ax=ax, label=label)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(f"Mixed right/top traction: {title}")
            ax.set_aspect("equal")
            fig.tight_layout()
            fig.savefig(path, dpi=200)
            plt.close(fig)

        fig, ax = plt.subplots()
        magnitude = np.sqrt(result.u**2 + result.v**2)
        image = ax.pcolormesh(x, y, magnitude, shading="auto", alpha=0.7)
        fig.colorbar(image, ax=ax, label="displacement magnitude")
        ax.quiver(x, y, result.u, result.v, color="black", angles="xy", scale_units="xy", scale=0.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Mixed right/top traction displacement vectors")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(VECTOR_PLOT_PATH, dpi=200)
        plt.close(fig)

        print()
        print("Plots written")
        for path in [
            CONVERGENCE_PLOT_PATH,
            V_PLOT_PATH,
            SIGMA_XX_PLOT_PATH,
            SIGMA_XY_PLOT_PATH,
            SIGMA_VM_PLOT_PATH,
            VECTOR_PLOT_PATH,
        ]:
            print(path.resolve())
    except Exception as exc:
        print()
        print(f"Matplotlib was not available; plotting skipped: {exc}")


def main() -> None:
    mesh = CartesianMesh2D(nx=NX, ny=NY, lx=L, ly=H)
    material = Material(E=E, nu=NU)
    options = SolverOptions(
        max_outer_iterations=200,
        tolerance=1.0e-8,
        under_relaxation_u=0.8,
        under_relaxation_v=0.8,
        verbose=True,
        print_frequency=10,
    )

    print("Mixed right/top traction case")
    print("Boundary conditions:")
    print("  left:   fixed (u=0, v=0)")
    print(f"  right:  traction (tx=0, ty=+{RIGHT_TRACTION_Y:.6e})")
    print(f"  top:    traction (tx=0, ty={TOP_TRACTION_Y:.6e})")
    print("  bottom: symmetry_y, meaning v=0 and du/dy=0")
    print()
    print("This case has no simple closed-form displacement solution.")
    print("The analytical comparison here is the total applied force and moment.")
    print()

    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        make_boundary_conditions(),
        body_force=(0.0, 0.0),
        options=options,
    ).solve()

    print_summary(mesh, material, result)
    write_plots(mesh, result)


if __name__ == "__main__":
    main()
