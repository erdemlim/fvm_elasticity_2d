"""Small input/output helpers for examples."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .solver import ElasticityResult


def save_result_npz(path: str | Path, result: ElasticityResult) -> None:
    """Save primary result fields and convergence history to an ``.npz`` file."""

    path = Path(path)
    np.savez(
        path,
        u=result.u,
        v=result.v,
        sigma_xx=result.sigma_xx,
        sigma_yy=result.sigma_yy,
        sigma_xy=result.sigma_xy,
        sigma_vm=result.sigma_vm,
        strain_xx=result.strain_xx,
        strain_yy=result.strain_yy,
        strain_xy=result.strain_xy,
        history=np.asarray(result.history, dtype=object),
        converged=result.converged,
        iterations=result.iterations,
    )
