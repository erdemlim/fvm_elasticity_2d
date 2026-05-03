import numpy as np

from fvm_elasticity_2d import CartesianMesh2D


def test_pure_bending_centerline_interpolation_exact_shape() -> None:
    from examples.pure_bending_verification import H, interpolate_centerline_v

    mesh = CartesianMesh2D(nx=4, ny=4, lx=4.0, ly=H)
    beta = 0.4
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    v = xx + 2.0 * yy

    line = interpolate_centerline_v(mesh, v, beta)

    assert line["x"].shape == (mesh.nx,)
    assert np.allclose(line["y"], 0.5 * H)
    assert np.allclose(line["v_num"], x + H)
