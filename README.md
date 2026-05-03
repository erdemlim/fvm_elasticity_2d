# fvm-elasticity-2d

Educational 2D structured Cartesian, cell-centred finite volume solver for
small-strain isotropic linear elasticity.

The first version intentionally stays narrow:

- uniform Cartesian meshes;
- plane-strain material response;
- static equilibrium;
- segregated `u` and `v` solves with explicit coupling terms;
- sparse matrices assembled with NumPy and SciPy.

## Install

From this directory:

```powershell
python -m pip install -e .[test]
```

The package itself depends only on `numpy` and `scipy`; tests use `pytest`.

If SciPy fails to import with a message like `numpy.core.multiarray failed to
import` or `A module that was compiled using NumPy 1.x cannot be run in NumPy
2.x`, the active Python environment has incompatible NumPy/SciPy binaries.
Install the project dependencies again in that same environment:

```powershell
python -m pip install --upgrade --force-reinstall "numpy<2" scipy
python -m pip install -e .[test]
```

With Anaconda, the cleanest option is often a fresh environment:

```powershell
conda create -n fvm-elasticity python=3.12 numpy<2 scipy pytest
conda activate fvm-elasticity
python -m pip install -e .[test]
```

## Basic Usage

```python
from fvm_elasticity_2d import (
    BoundaryCondition,
    CartesianMesh2D,
    Material,
    SegregatedElasticitySolver2D,
    SolverOptions,
)

mesh = CartesianMesh2D(nx=40, ny=10, lx=4.0, ly=1.0)
material = Material(E=210e9, nu=0.3)

bcs = [
    BoundaryCondition(side="left", type="fixed", value=(0.0, 0.0)),
    BoundaryCondition(side="right", type="traction", value=(1.0e6, 0.0)),
    BoundaryCondition(side="top", type="traction", value=(0.0, 0.0)),
    BoundaryCondition(side="bottom", type="traction", value=(0.0, 0.0)),
]

options = SolverOptions(verbose=True)
solver = SegregatedElasticitySolver2D(mesh, material, bcs, options=options)
result = solver.solve()

print(result.converged)
print(result.history[-1])
print(result.u.shape, result.v.shape)
```

With `verbose=True`, the solver prints one convergence row per outer iteration:
`du_norm`, `dv_norm`, `res_u`, `res_v`, the maximum convergence measure, and
`rate = max_current / max_previous`.  The same values are stored in
`result.history`, including the `convergence_rate` key for plotting or later
inspection.

Fields are stored as NumPy arrays with shape `(ny, nx)` and are indexed as
`field[j, i]`.  Flattened vectors use row-major cell ids `p = j * nx + i`.

## Boundary Conditions

Supported boundary types:

- `fixed`: prescribed displacement `(uB, vB)`;
- `traction`: prescribed physical outward traction `(tx, ty)`;
- `symmetry_x`: boundary normal to x, enforcing `u = 0` and `dv/dx = 0`;
- `symmetry_y`: boundary normal to y, enforcing `v = 0` and `du/dy = 0`;
- `zero_gradient`: zero normal derivative for both displacement components.

For patch tests and manufactured solutions, `fixed` and `traction` values may
also be callables:

```python
BoundaryCondition("left", "fixed", lambda x, y: (1.0e-3 * x, -2.0e-4 * y))
```

## Examples

Run these from the project directory:

```powershell
python examples\patch_test.py
python examples\body_force_bar.py
python examples\cantilever_beam.py
python examples\manufactured_solution.py
python examples\pure_bending_verification.py
```

The examples print convergence and diagnostic information without plotting
dependencies, so they can be used as lightweight verification scripts.

## Tests

```powershell
python -m pytest
```

The tests cover material constants, mesh indexing and neighbours, sparse
assembly signs/stencils, boundary contributions, and a small linear patch test.

## Implementation Notes

The segregated equations assemble scalar diffusion-like matrices for the
currently solved displacement component.  Cross-derivative coupling terms are
evaluated explicitly from the latest available displacement field and placed on
the RHS.  Boundary faces are treated face-by-face: fixed values add a half-cell
Dirichlet coefficient, traction adds force directly to the RHS, symmetry applies
fixed normal displacement plus zero tangential gradient, and zero-gradient faces
add no missing-neighbour contribution.

Boundary-adjacent corner values for coupling terms use prescribed displacement
values when available.  Otherwise, missing samples fall back to nearest-cell
extrapolation, which is equivalent to a simple zero-normal-gradient ghost value.
