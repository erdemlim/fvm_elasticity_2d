"""Segregated finite volume solver for 2D linear elasticity."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, spsolve

from .assembly import assemble_u_system, assemble_v_system
from .boundary import BoundaryCondition
from .fields import body_force_to_arrays, vector_to_field
from .material import Material
from .mesh import CartesianMesh2D
from .postprocess import compute_strain_stress


@dataclass(frozen=True)
class SolverOptions:
    """Numerical controls for the segregated outer iteration and linear solves."""

    max_outer_iterations: int = 500
    tolerance: float = 1.0e-8
    under_relaxation_u: float = 0.8
    under_relaxation_v: float = 0.8
    linear_solver_tolerance: float = 1.0e-10
    linear_solver_maxiter: int = 10000
    linear_solver: str = "spsolve"
    verbose: bool = False
    print_frequency: int = 1

    def __post_init__(self) -> None:
        """Validate option ranges before the solver starts."""

        if self.max_outer_iterations <= 0:
            raise ValueError("max_outer_iterations must be positive.")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive.")
        if not (0.0 < self.under_relaxation_u <= 1.0):
            raise ValueError("under_relaxation_u must be in (0, 1].")
        if not (0.0 < self.under_relaxation_v <= 1.0):
            raise ValueError("under_relaxation_v must be in (0, 1].")
        if self.linear_solver_tolerance <= 0.0:
            raise ValueError("linear_solver_tolerance must be positive.")
        if self.linear_solver_maxiter <= 0:
            raise ValueError("linear_solver_maxiter must be positive.")
        if self.linear_solver not in {"spsolve", "cg"}:
            raise ValueError("linear_solver must be 'spsolve' or 'cg'.")
        if self.print_frequency <= 0:
            raise ValueError("print_frequency must be positive.")


@dataclass
class ElasticityResult:
    """Container returned by the solver with fields, stresses, and history."""

    u: np.ndarray
    v: np.ndarray
    sigma_xx: np.ndarray
    sigma_yy: np.ndarray
    sigma_xy: np.ndarray
    sigma_zz: np.ndarray
    sigma_vm: np.ndarray
    strain_xx: np.ndarray
    strain_yy: np.ndarray
    strain_xy: np.ndarray
    history: list[dict[str, float | int]]
    converged: bool
    iterations: int
    metadata: dict[str, float | int | str] = field(default_factory=dict)


def _coerce_options(options: SolverOptions | dict[str, object] | None) -> SolverOptions:
    """Accept either a SolverOptions instance, a dict, or ``None``."""

    if options is None:
        return SolverOptions()
    if isinstance(options, SolverOptions):
        return options
    return SolverOptions(**options)


def _solve_linear_system(matrix: csr_matrix, rhs: np.ndarray, options: SolverOptions) -> np.ndarray:
    """Solve one sparse scalar displacement system and check the result."""

    if options.linear_solver == "cg":
        solution, info = cg(
            matrix,
            rhs,
            rtol=options.linear_solver_tolerance,
            maxiter=options.linear_solver_maxiter,
        )
        if info != 0:
            raise RuntimeError(f"CG failed to converge, scipy info={info}.")
    else:
        solution = spsolve(matrix, rhs)

    if not np.all(np.isfinite(solution)):
        raise RuntimeError("Linear solve produced non-finite values. Check boundary constraints.")
    return np.asarray(solution, dtype=float)


def _print_convergence_header() -> None:
    """Print column headings for verbose segregated convergence output."""

    print(
        f"{'iter':>6} {'du_norm':>12} {'dv_norm':>12} "
        f"{'res_u':>12} {'res_v':>12} {'max':>12} {'rate':>10}"
    )


def _print_convergence_row(entry: dict[str, float | int]) -> None:
    """Print one formatted outer-iteration convergence-history entry."""

    rate = entry["convergence_rate"]
    rate_text = "     ---" if not np.isfinite(rate) else f"{rate:10.3e}"
    print(
        f"{entry['iteration']:6d} "
        f"{entry['du_norm']:12.3e} "
        f"{entry['dv_norm']:12.3e} "
        f"{entry['res_u']:12.3e} "
        f"{entry['res_v']:12.3e} "
        f"{entry['max']:12.3e} "
        f"{rate_text}"
    )


class SegregatedElasticitySolver2D:
    """Solve 2D static linear elasticity by segregated u/v iterations."""

    def __init__(
        self,
        mesh: CartesianMesh2D,
        material: Material,
        boundary_conditions: Iterable[BoundaryCondition],
        body_force: tuple[float | np.ndarray, float | np.ndarray] | None = None,
        options: SolverOptions | dict[str, object] | None = None,
    ) -> None:
        """Store mesh, material, boundary data, body force, and solver options."""

        self.mesh = mesh
        self.material = material
        self.boundary_conditions = list(boundary_conditions)
        self.body_force = body_force_to_arrays(mesh, body_force)
        self.options = _coerce_options(options)

    def solve(self) -> ElasticityResult:
        """Run segregated u/v iterations until the convergence criterion is met."""

        options = self.options
        small = 1.0e-30
        u = np.zeros(self.mesh.n_cells, dtype=float)
        v = np.zeros(self.mesh.n_cells, dtype=float)
        history: list[dict[str, float | int]] = []
        converged = False
        previous_max_measure: float | None = None

        if options.verbose:
            _print_convergence_header()

        for iteration in range(1, options.max_outer_iterations + 1):
            u_old = u.copy()
            v_old = v.copy()

            # The x-equation matrix contains only the implicit u stencil; all
            # derivatives of v enter the RHS through current corner values.
            v_field = vector_to_field(v, self.mesh)
            Au, bu = assemble_u_system(
                self.mesh,
                self.material,
                v_field,
                self.body_force,
                self.boundary_conditions,
            )
            u_star = _solve_linear_system(Au, bu, options)
            u = options.under_relaxation_u * u_star + (1.0 - options.under_relaxation_u) * u_old

            # The y-equation is assembled after the relaxed u update, making
            # each outer sweep a Gauss-Seidel style segregated iteration.
            u_field = vector_to_field(u, self.mesh)
            Av, bv = assemble_v_system(
                self.mesh,
                self.material,
                u_field,
                self.body_force,
                self.boundary_conditions,
            )
            v_star = _solve_linear_system(Av, bv, options)
            v = options.under_relaxation_v * v_star + (1.0 - options.under_relaxation_v) * v_old

            du_norm = np.linalg.norm(u - u_old) / max(np.linalg.norm(u), small)
            dv_norm = np.linalg.norm(v - v_old) / max(np.linalg.norm(v), small)
            res_u = np.linalg.norm(bu - Au @ u) / max(np.linalg.norm(bu), small)
            res_v = np.linalg.norm(bv - Av @ v) / max(np.linalg.norm(bv), small)
            max_measure = max(du_norm, dv_norm, res_u, res_v)
            if previous_max_measure is None or previous_max_measure <= small:
                convergence_rate = np.nan
            else:
                convergence_rate = max_measure / previous_max_measure

            entry = {
                "iteration": iteration,
                "du_norm": float(du_norm),
                "dv_norm": float(dv_norm),
                "res_u": float(res_u),
                "res_v": float(res_v),
                "max": float(max_measure),
                "convergence_rate": float(convergence_rate),
            }
            history.append(entry)

            if options.verbose and (
                iteration == 1
                or iteration % options.print_frequency == 0
                or max_measure < options.tolerance
            ):
                _print_convergence_row(entry)

            if max_measure < options.tolerance:
                converged = True
                break
            previous_max_measure = max_measure

        u_field = vector_to_field(u, self.mesh)
        v_field = vector_to_field(v, self.mesh)
        post = compute_strain_stress(
            self.mesh,
            self.material,
            u_field,
            v_field,
            self.boundary_conditions,
        )

        return ElasticityResult(
            u=u_field,
            v=v_field,
            sigma_xx=post["sigma_xx"],
            sigma_yy=post["sigma_yy"],
            sigma_xy=post["sigma_xy"],
            sigma_zz=post["sigma_zz"],
            sigma_vm=post["sigma_vm"],
            strain_xx=post["strain_xx"],
            strain_yy=post["strain_yy"],
            strain_xy=post["strain_xy"],
            history=history,
            converged=converged,
            iterations=len(history),
            metadata={
                "linear_solver": options.linear_solver,
                "tolerance": options.tolerance,
            },
        )
