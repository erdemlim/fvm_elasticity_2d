from __future__ import annotations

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


def main() -> None:
    mesh = CartesianMesh2D(nx=16, ny=8, lx=2.0, ly=1.0)
    material = Material(E=100.0, nu=0.25)

    a, b, c, d = 1.0e-3, -2.0e-4, 3.0e-4, -4.0e-4

    def exact(x: float, y: float) -> tuple[float, float]:
        return a * x + b * y, c * x + d * y

    bcs = [
        BoundaryCondition("left", "fixed", exact),
        BoundaryCondition("right", "fixed", exact),
        BoundaryCondition("bottom", "fixed", exact),
        BoundaryCondition("top", "fixed", exact),
    ]
    options = SolverOptions(
        max_outer_iterations=50,
        tolerance=1.0e-11,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
        verbose=True,
    )

    print("Patch test convergence")
    result = SegregatedElasticitySolver2D(mesh, material, bcs, options=options).solve()
    x, y = mesh.cell_centers()
    u_exact = a * x + b * y
    v_exact = c * x + d * y

    u_error = np.max(np.abs(result.u - u_exact))
    v_error = np.max(np.abs(result.v - v_exact))

    print()
    print("Patch test summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"max |u-u_exact|: {u_error:.3e}")
    print(f"max |v-v_exact|: {v_error:.3e}")
    print(f"sigma_xx range: {np.ptp(result.sigma_xx):.3e}")
    print(f"sigma_yy range: {np.ptp(result.sigma_yy):.3e}")
    print(f"sigma_xy range: {np.ptp(result.sigma_xy):.3e}")


if __name__ == "__main__":
    main()
