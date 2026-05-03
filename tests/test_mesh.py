import numpy as np
import pytest

from fvm_elasticity_2d import CartesianMesh2D


def test_mesh_geometry_and_cell_count() -> None:
    mesh = CartesianMesh2D(nx=4, ny=3, lx=2.0, ly=1.5)

    assert mesh.n_cells == 12
    assert mesh.shape == (3, 4)
    assert np.isclose(mesh.dx, 0.5)
    assert np.isclose(mesh.dy, 0.5)
    assert np.isclose(mesh.volume, 0.25)
    assert np.isclose(mesh.Se, 0.5)
    assert np.isclose(mesh.Sn, 0.5)


def test_cell_indexing_is_row_major() -> None:
    mesh = CartesianMesh2D(nx=4, ny=3, lx=1.0, ly=1.0)

    assert mesh.cell_id(0, 0) == 0
    assert mesh.cell_id(3, 0) == 3
    assert mesh.cell_id(0, 1) == 4
    assert mesh.cell_id(2, 2) == 10
    assert mesh.ij_from_cell_id(10) == (2, 2)


def test_neighbour_lookup_and_boundaries() -> None:
    mesh = CartesianMesh2D(nx=4, ny=3, lx=1.0, ly=1.0)

    assert mesh.east(1, 1) == mesh.cell_id(2, 1)
    assert mesh.west(1, 1) == mesh.cell_id(0, 1)
    assert mesh.north(1, 1) == mesh.cell_id(1, 2)
    assert mesh.south(1, 1) == mesh.cell_id(1, 0)

    assert mesh.east(3, 1) is None
    assert mesh.west(0, 1) is None
    assert mesh.north(1, 2) is None
    assert mesh.south(1, 0) is None

    assert mesh.is_east_boundary(3, 1)
    assert mesh.is_west_boundary(0, 1)
    assert mesh.is_north_boundary(1, 2)
    assert mesh.is_south_boundary(1, 0)


def test_invalid_cell_indices_raise() -> None:
    mesh = CartesianMesh2D(nx=2, ny=2, lx=1.0, ly=1.0)

    with pytest.raises(IndexError):
        mesh.cell_id(2, 0)
