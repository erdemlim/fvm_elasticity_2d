"""Material model helpers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Material:
    """Small-strain isotropic linear elastic material.

    The first implementation is intentionally plane-strain only.  The Lame
    constants are computed once at construction and exposed as ``mu`` and
    ``lam`` for assembly and postprocessing.
    """

    E: float
    nu: float
    plane_strain: bool = True
    mu: float = field(init=False)
    lam: float = field(init=False)

    def __post_init__(self) -> None:
        """Validate material inputs and compute plane-strain Lame constants."""

        if self.E <= 0.0:
            raise ValueError("Young's modulus E must be positive.")
        if not self.plane_strain:
            raise NotImplementedError("Only plane strain is implemented.")
        if not (-1.0 < self.nu < 0.5):
            raise ValueError("Plane-strain Poisson's ratio must satisfy -1 < nu < 0.5.")

        mu = self.E / (2.0 * (1.0 + self.nu))
        lam = self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "lam", lam)
