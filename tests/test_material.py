import numpy as np
import pytest

from fvm_elasticity_2d import Material


def test_plane_strain_lame_constants() -> None:
    material = Material(E=210.0, nu=0.3)

    expected_mu = 210.0 / (2.0 * (1.0 + 0.3))
    expected_lam = 210.0 * 0.3 / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))

    assert np.isclose(material.mu, expected_mu)
    assert np.isclose(material.lam, expected_lam)


@pytest.mark.parametrize("nu", [0.5, 0.51, -1.0, -1.1])
def test_reject_invalid_plane_strain_poisson_ratio(nu: float) -> None:
    with pytest.raises(ValueError):
        Material(E=1.0, nu=nu)


def test_reject_plane_stress_for_initial_version() -> None:
    with pytest.raises(NotImplementedError):
        Material(E=1.0, nu=0.3, plane_strain=False)
