"""Regression guard: xarray + zarr are REQUIRED runtime deps, not optional.

The per-study zarr run-store (``spatio_flux.runners.run_store``), the quantitative
grading hooks (``spatio_flux.evaluators.open_run`` → ``observable_monotone`` /
``observable_band`` …) and the plotly run viz all ``import xarray``. They were
only pulled in transitively via viva-munk / viva-superpowers, which depend on
``viva-emitters`` WITHOUT its ``[xarray]`` extra — so xarray/zarr were absent from
the locked env. ``write_run_zarr`` then raised ``ModuleNotFoundError``, no zarr was
written, and the growth tests (n_particles / particle_mass) for every particle /
dFBA study silently failed to read any observable.

Unlike the other run-store tests, this module deliberately does NOT
``pytest.importorskip("xarray")`` — an importorskip can never catch a
missing-dependency regression, it just hides it. pyproject now declares
``viva-emitters[xarray]`` as a first-class dependency; this test fails loudly if
that regresses.
"""
from __future__ import annotations

import os


def test_xarray_and_zarr_are_importable():
    # Must be present in the locked env (viva-emitters[xarray] in pyproject).
    import xarray  # noqa: F401
    import zarr  # noqa: F401


def test_particle_run_persists_nonzero_count_and_mass(tmp_path):
    """A particle trajectory must round-trip through the run-store with a
    growing n_particles and an emitted particle_mass observable — the exact
    pair the br_particles_dfba growth tests read from the zarr."""
    import numpy as np
    import xarray as xr

    from spatio_flux.runners.run_store import write_run_zarr, zarr_store_path
    from spatio_flux import evaluators as EV

    slug = "dep_guard"
    study_dir = os.path.join(str(tmp_path), "studies", slug)
    os.makedirs(study_dir, exist_ok=True)

    # 1 -> 2 -> 3 particles, each carrying a growing mass (mirrors the dFBA agents).
    traj = [
        {"global_time": 0.0, "particles": {"A": {"position": (0.0, 0.0), "mass": 1.0}}},
        {"global_time": 1.0, "particles": {"A": {"position": (1.0, 0.0), "mass": 1.5},
                                           "B": {"position": (2.0, 0.0), "mass": 1.0}}},
        {"global_time": 2.0, "particles": {"A": {"position": (2.0, 0.0), "mass": 2.0},
                                           "B": {"position": (3.0, 0.0), "mass": 1.5},
                                           "C": {"position": (4.0, 0.0), "mass": 1.0}}},
    ]
    write_run_zarr(study_dir, f"{slug}-reproduce", traj,
                   provenance={"composite": "test", "run_id": f"{slug}-reproduce"})

    ds = xr.open_zarr(zarr_store_path(study_dir, f"{slug}-reproduce"))
    assert "n_particles" in ds.data_vars
    assert "particle_mass" in ds.data_vars
    assert list(ds["n_particles"].values) == [1, 2, 3]  # not stuck at 0
    assert float(np.nansum(ds["particle_mass"].values[-1])) > 0.0

    # And the grading hooks read them as monotone-increasing (FAIL -> PASS).
    reg: dict = {}
    EV.register_evaluators(reg)
    for obs in ("n_particles", "particle_mass"):
        test = {"name": obs, "measure": {"kind": "observable_monotone", "slug": slug,
                                         "observable": obs, "direction": "increasing"},
                "pass_if": {"op": "monotone", "tolerance": 0.01}}
        out = reg["observable_monotone"](test, None, os.path.join(str(tmp_path)))
        assert out["result"] == "PASS", f"{obs}: {out}"
        assert out["evaluated_by"] == "code"
