import numpy as np

from fvm_elasticity_2d import BoundaryCondition, CartesianMesh2D, Material
from fvm_elasticity_2d.assembly import assemble_u_system, assemble_v_system, coupling_from_u


def test_matrix_shape_and_signs_with_fixed_boundary() -> None:
    mesh = CartesianMesh2D(nx=3, ny=3, lx=3.0, ly=3.0)
    material = Material(E=10.0, nu=0.25)
    v = np.zeros(mesh.shape)
    bcs = [BoundaryCondition("left", "fixed", (0.0, 0.0))]

    matrix, rhs = assemble_u_system(mesh, material, v, None, bcs)

    assert matrix.shape == (mesh.n_cells, mesh.n_cells)
    assert rhs.shape == (mesh.n_cells,)
    assert np.all(matrix.diagonal() >= 0.0)

    off_diagonal = matrix - matrix.multiply(np.eye(mesh.n_cells))
    assert np.all(off_diagonal.data <= 0.0)


def test_internal_u_stencil_coefficients() -> None:
    mesh = CartesianMesh2D(nx=3, ny=3, lx=3.0, ly=3.0)
    material = Material(E=10.0, nu=0.25)
    v = np.zeros(mesh.shape)

    matrix, _ = assemble_u_system(mesh, material, v, None, None)
    p = mesh.cell_id(1, 1)
    row = matrix.getrow(p).toarray().ravel()

    a_e = (2.0 * material.mu + material.lam) * mesh.dy / mesh.dx
    a_w = a_e
    a_n = material.mu * mesh.dx / mesh.dy
    a_s = a_n

    assert np.isclose(row[p], a_e + a_w + a_n + a_s)
    assert np.isclose(row[mesh.cell_id(2, 1)], -a_e)
    assert np.isclose(row[mesh.cell_id(0, 1)], -a_w)
    assert np.isclose(row[mesh.cell_id(1, 2)], -a_n)
    assert np.isclose(row[mesh.cell_id(1, 0)], -a_s)


def test_internal_v_stencil_coefficients() -> None:
    mesh = CartesianMesh2D(nx=3, ny=3, lx=3.0, ly=3.0)
    material = Material(E=10.0, nu=0.25)
    u = np.zeros(mesh.shape)

    matrix, _ = assemble_v_system(mesh, material, u, None, None)
    p = mesh.cell_id(1, 1)
    row = matrix.getrow(p).toarray().ravel()

    a_e = material.mu * mesh.dy / mesh.dx
    a_w = a_e
    a_n = (2.0 * material.mu + material.lam) * mesh.dx / mesh.dy
    a_s = a_n

    assert np.isclose(row[p], a_e + a_w + a_n + a_s)
    assert np.isclose(row[mesh.cell_id(2, 1)], -a_e)
    assert np.isclose(row[mesh.cell_id(0, 1)], -a_w)
    assert np.isclose(row[mesh.cell_id(1, 2)], -a_n)
    assert np.isclose(row[mesh.cell_id(1, 0)], -a_s)


def test_fixed_boundary_adds_diagonal_and_rhs() -> None:
    mesh = CartesianMesh2D(nx=1, ny=1, lx=2.0, ly=1.0)
    material = Material(E=10.0, nu=0.25)
    v = np.zeros(mesh.shape)
    bcs = [BoundaryCondition("left", "fixed", (2.0, 0.0))]

    matrix, rhs = assemble_u_system(mesh, material, v, None, bcs)
    coeff = (2.0 * material.mu + material.lam) * mesh.dy / (0.5 * mesh.dx)

    assert np.isclose(matrix[0, 0], coeff)
    assert np.isclose(rhs[0], coeff * 2.0)


def test_traction_boundary_adds_rhs_only() -> None:
    mesh = CartesianMesh2D(nx=1, ny=1, lx=2.0, ly=1.0)
    material = Material(E=10.0, nu=0.25)
    v = np.zeros(mesh.shape)

    matrix_free, rhs_free = assemble_u_system(mesh, material, v, None, None)
    matrix_loaded, rhs_loaded = assemble_u_system(
        mesh,
        material,
        v,
        None,
        [BoundaryCondition("right", "traction", (3.0, 0.0))],
    )

    assert (matrix_loaded - matrix_free).nnz == 0
    assert np.isclose(rhs_loaded[0] - rhs_free[0], 3.0 * mesh.dy)


def test_zero_gradient_boundary_is_safe_on_single_cell() -> None:
    mesh = CartesianMesh2D(nx=1, ny=1, lx=1.0, ly=1.0)
    material = Material(E=10.0, nu=0.25)
    u = np.zeros(mesh.shape)

    matrix, rhs = assemble_v_system(
        mesh,
        material,
        u,
        None,
        [BoundaryCondition("top", "zero_gradient")],
    )

    assert matrix.shape == (1, 1)
    assert rhs.shape == (1,)


def test_mixed_derivative_coupling_for_u_equals_xy() -> None:
    mesh = CartesianMesh2D(nx=5, ny=5, lx=2.5, ly=2.0)
    material = Material(E=10.0, nu=0.25)
    x, y = mesh.cell_centers()
    u = x * y

    numerical = coupling_from_u(mesh, material, u, i=2, j=2)
    expected = (material.lam + material.mu) * mesh.dx * mesh.dy

    assert np.isclose(numerical, expected)
