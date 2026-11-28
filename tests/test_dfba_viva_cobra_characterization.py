"""Characterization (golden-master) test for the dynamic-FBA kernel.

Locks the observable behavior of ``run_fba_update`` on the textbook
(``ecoli core``) model BEFORE delegating the FBA/MM science to viva-cobra, so
the refactor is provably behavior-preserving. The trajectory below was captured
from the pre-refactor spatio-flux kernel (glucose depletion + acetate overflow,
biomass ~0.1 -> ~0.66 over 25 steps at box_volume_L=1.0).

If this test changes, the dFBA *numerics* changed — that must be an intentional,
reviewed change, never a silent side effect of the viva-cobra migration.
"""
import math

import pytest

from spatio_flux.processes.dfba import (
    MODEL_REGISTRY_DFBA,
    load_fba_model,
    _wrap_with_solver,
    run_fba_update,
)

# Golden trajectory from the pre-viva-cobra kernel (box_volume_L = 1.0).
GOLDEN = {
    "biomass": [0.1, 0.10794326, 0.11651531, 0.12576552, 0.13574707, 0.14651718,
                0.15813746, 0.17067416, 0.18419851, 0.19878709, 0.21452208,
                0.23149167, 0.24979042, 0.2695195, 0.29078709, 0.31370857,
                0.33840674, 0.36501183, 0.39366135, 0.42449965, 0.45767693,
                0.49334749, 0.53166673, 0.57278591, 0.61684329, 0.66394821],
    "glucose": [10.0, 9.9047619, 9.80200585, 9.69114553, 9.57155034, 9.44254241,
                9.30339342, 9.15332141, 8.99148743, 8.81699227, 8.62887317,
                8.42610074, 8.20757619, 7.97212905, 7.7185158, 7.44541969,
                7.15145258, 6.83515973, 6.49502887, 6.12950617, 5.73702245,
                5.31603586, 4.86510106, 4.38298295, 3.86884827, 3.32260062],
    "acetate": [0.0, 0.01210805, 0.02508394, 0.03897877, 0.05384415, 0.06973143,
                0.08669077, 0.10476979, 0.12401186, 0.1444539, 0.16612338,
                0.18903444, 0.21318278, 0.2385389, 0.26503898, 0.29257281,
                0.32096725, 0.34996363, 0.37918612, 0.40809715, 0.43593273,
                0.46160692, 0.48356634, 0.49956119, 0.50627005, 0.49865411],
}


def _dfba_config():
    reg = MODEL_REGISTRY_DFBA["ecoli core"]
    return {
        "model_file": reg["model_file"],
        "substrate_update_reactions": reg["substrate_update_reactions"],
        "kinetic_params": reg["kinetic_params"],
        "bounds": reg["bounds"],
        "box_volume_L": 1.0,
    }


def _simulate(n_steps):
    config = _dfba_config()
    model = _wrap_with_solver(
        load_fba_model(model_file=config["model_file"], bounds=config["bounds"], solver=None),
        None,
    )
    substrates = {"glucose": 10.0, "acetate": 0.0}
    biomass = 0.1
    interval = 1.0
    traj = {"biomass": [biomass], "glucose": [substrates["glucose"]], "acetate": [substrates["acetate"]]}
    for _ in range(n_steps):
        upd = run_fba_update(model, config, substrates, biomass, interval)
        biomass += upd["biomass"]
        for s, d in upd["substrates"].items():
            substrates[s] += d
        traj["biomass"].append(biomass)
        traj["glucose"].append(substrates["glucose"])
        traj["acetate"].append(substrates["acetate"])
    return traj


def test_dfba_trajectory_matches_golden():
    n = len(GOLDEN["biomass"]) - 1
    traj = _simulate(n)
    for key, golden in GOLDEN.items():
        got = traj[key]
        assert len(got) == len(golden), f"{key}: length drift"
        for i, (g, h) in enumerate(zip(got, golden)):
            assert math.isclose(g, h, rel_tol=1e-6, abs_tol=1e-8), (
                f"{key}[{i}] diverged: got {g!r}, golden {h!r}"
            )


def test_dfba_qualitative_behavior():
    """Sanity envelope the golden numbers encode: growth, glucose drawdown, acetate overflow."""
    traj = _simulate(25)
    assert traj["biomass"][-1] > traj["biomass"][0]          # growth
    assert traj["glucose"][-1] < traj["glucose"][0]          # glucose consumed
    assert max(traj["acetate"]) > 0.4                        # acetate secreted (overflow)
    assert all(g >= -1e-9 for g in traj["glucose"])          # no negative concentrations


def _single_step(box_volume_L):
    config = _dfba_config()
    config["box_volume_L"] = box_volume_L
    model = _wrap_with_solver(
        load_fba_model(model_file=config["model_file"], bounds=config["bounds"], solver=None),
        None,
    )
    return run_fba_update(model, config, {"glucose": 10.0, "acetate": 0.0}, 0.1, 1.0)


def test_box_volume_budget_cap_is_local():
    """The per-box substrate budget cap is spatio-flux's own layer, NOT delegated to
    viva-cobra. With a tiny box volume the budget binds below the MM rate and the box
    depletes in one step; with V=1.0 the same step is MM-limited. This distinguishes
    the local spatial physics from the reused MM kinetics."""
    budget_bound = _single_step(box_volume_L=0.001)
    mm_limited = _single_step(box_volume_L=1.0)

    # tiny box: budget caps uptake so the whole box's glucose is consumed this step
    assert math.isclose(budget_bound["substrates"]["glucose"], -10.0, abs_tol=1e-6)
    # unit box: uptake is MM-rate-limited (Vmax=1, Km=0.5, S=10 -> ~0.952 mmol/gDW/h)
    assert math.isclose(mm_limited["substrates"]["glucose"], -0.0952381, rel_tol=1e-5)
    # the budget cap must actually bind (strictly more consumed than the MM rate)
    assert budget_bound["substrates"]["glucose"] < mm_limited["substrates"]["glucose"]
