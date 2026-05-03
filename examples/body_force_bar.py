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
    mesh = CartesianMesh2D(nx=10, ny=40, lx=0.2, ly=1.0)
    material = Material(E=200.0e9, nu=0.3)
    density = 7800.0
    gravity = 9.81

    bcs = [
        BoundaryCondition("bottom", "fixed", (0.0, 0.0)),
        BoundaryCondition("top", "traction", (0.0, 0.0)),
        BoundaryCondition("left", "symmetry_x"),
        BoundaryCondition("right", "symmetry_x"),
    ]
    options = SolverOptions(
        max_outer_iterations=1000,
        tolerance=1.0e-8,
        under_relaxation_u=1.0,
        under_relaxation_v=1.0,
        verbose=True,
    )
    print("Body-force bar convergence")
    result = SegregatedElasticitySolver2D(
        mesh,
        material,
        bcs,
        body_force=(0.0, -density * gravity),
        options=options,
    ).solve()

    top_v = float(np.mean(result.v[-1, :]))
    bottom_v = float(np.mean(result.v[0, :]))

    print()
    print("Body-force bar summary")
    print(f"converged: {result.converged} in {result.iterations} iterations")
    print(f"mean bottom v: {bottom_v:.6e}")
    print(f"mean top v: {top_v:.6e}")
    print(f"sigma_yy min/max: {np.min(result.sigma_yy):.6e}, {np.max(result.sigma_yy):.6e}")


if __name__ == "__main__":
    main()
