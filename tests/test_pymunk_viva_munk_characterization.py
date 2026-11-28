"""Characterization (golden-master) test for PymunkParticleMovement.

Locks the particle physics BEFORE/AFTER delegating the engine to viva-munk's
PymunkProcess (PymunkParticleMovement now subclasses it and routes raw pymunk
body construction through the inherited build_circle_body/build_segment_body
primitives). The trajectory below was captured from the pre-subclass kernel on a
FIXED initial state (2 circles + 1 rotating segment) with jitter seeded, and the
post-subclass kernel reproduces it bit-for-bit.

If this test changes, the particle physics changed — that must be an intentional,
reviewed change, never a silent side effect of the viva-munk migration.
"""
import json
import math
import random

import pytest

from spatio_flux.core import build_core
from spatio_flux.processes.pymunk_particles import PymunkParticleMovement

BOUNDS = (200.0, 200.0)
CONFIG = {
    "bounds": BOUNDS, "substeps": 20, "damping_per_second": 0.98,
    "gravity": -9.81, "friction": 0.8, "elasticity": 0.0,
    "jitter_per_second": 1e-2, "diffusion_rate": 1e-1,
    "circle_density": 0.015, "segment_density": 0.02,
}
INIT = {
    "a": {"shape": "circle", "mass": 1.5, "position": (60.0, 150.0), "velocity": (2.0, 0.0)},
    "b": {"shape": "circle", "mass": 3.0, "position": (120.0, 120.0), "velocity": (-1.0, 1.0)},
    "c": {"shape": "segment", "mass": 2.0, "radius": 4.0, "angle": 0.3,
          "position": (100.0, 170.0), "velocity": (0.0, 0.0)},
}
N_STEPS = 15

# Golden trajectory (pre-subclass kernel, fixed state, random.seed(2024)).
GOLDEN = json.loads(
    '[{"a": {"pos": [61.98182859, 145.37099701], "vel": [1.96228155, -9.7131589], "ang": 0.0}, "b": {"pos": [119.0101906, 116.36072906], "vel": [-0.97872333, -8.73486797], "ang": 0.0}, "c": {"pos": [100.00208678, 165.36865209], "vel": [0.00043167, -9.71462431], "ang": 0.29997061}}, {"a": {"pos": [63.92441289, 131.12014542], "vel": [1.91964867, -19.23374684], "ang": 0.0}, "b": {"pos": [118.03814471, 103.08005632], "vel": [-0.9626571, -18.27628477], "ang": 0.0}, "c": {"pos": [100.00163181, 151.11497742], "vel": [-0.00088453, -19.23629259], "ang": 0.30052051}}, {"a": {"pos": [65.82837786, 107.43564135], "vel": [1.88695431, -28.56773458], "ang": 0.0}, "b": {"pos": [117.08608005, 80.34561762], "vel": [-0.9411703, -27.62840739], "ang": 0.0}, "c": {"pos": [100.001394, 127.43233465], "vel": [0.00102673, -28.56525329], "ang": 0.30090303}}, {"a": {"pos": [67.69452697, 74.50953088], "vel": [1.84538541, -37.71420711], "ang": 0.0}, "b": {"pos": [116.15443682, 48.3487576], "vel": [-0.92125766, -36.79222988], "ang": 0.0}, "c": {"pos": [99.99995392, 94.50650058], "vel": [-0.00490551, -37.71273626], "ang": 0.30085139}}, {"a": {"pos": [69.52749176, 32.52103986], "vel": [1.81580982, -46.67988885], "ang": 0.0}, "b": {"pos": [115.24286318, 7.27354268], "vel": [-0.59500974, 0.0], "ang": 0.0}, "c": {"pos": [99.99778606, 52.52356439], "vel": [0.00035094, -46.67083012], "ang": 0.30046804}}, {"a": {"pos": [71.05766749, 5.63175035], "vel": [1.18691423, -0.0], "ang": 0.0}, "b": {"pos": [114.47570934, 7.87768437], "vel": [-2.02054872, -0.0], "ang": 0.0}, "c": {"pos": [98.71518125, 7.42720989], "vel": [-3.21970725, 1.48829224], "ang": 0.86648064}}, {"a": {"pos": [72.23201165, 5.63178377], "vel": [1.16187305, 0.0], "ang": 0.0}, "b": {"pos": [112.47420735, 7.87880763], "vel": [-1.98107971, 0.0], "ang": 0.0}, "c": {"pos": [96.6684385, 9.18512256], "vel": [-0.83827938, 0.30087475], "ang": 1.00827251}}, {"a": {"pos": [73.38154161, 5.63186749], "vel": [1.13872033, -0.0], "ang": 0.0}, "b": {"pos": [110.51130225, 7.87884338], "vel": [-1.94094648, -0.0], "ang": 0.0}, "c": {"pos": [96.85455302, 9.11917078], "vel": [1.32376762, -0.49386886], "ang": 0.98809389}}, {"a": {"pos": [74.51011389, 5.63197475], "vel": [1.11710145, 0.0], "ang": 0.0}, "b": {"pos": [110.29809001, 7.87901854], "vel": [0.0001388, -3.49e-05], "ang": 0.0}, "c": {"pos": [96.8641091, 9.11563348], "vel": [0.0001087, 1.143e-05], "ang": 0.98711344}}, {"a": {"pos": [75.61824934, 5.63171347], "vel": [1.09819796, -0.0], "ang": 0.0}, "b": {"pos": [110.29806112, 7.87882376], "vel": [-9.56e-06, 2.41e-06], "ang": 0.0}, "c": {"pos": [96.86399853, 9.11559659], "vel": [-7.49e-06, -7.9e-07], "ang": 0.98711114}}, {"a": {"pos": [76.70452101, 5.63191551], "vel": [1.07651723, -0.0], "ang": 0.0}, "b": {"pos": [110.29823741, 7.8791894], "vel": [8.19e-06, -2.06e-06], "ang": 0.0}, "c": {"pos": [96.86401998, 9.11558335], "vel": [6.41e-06, 6.8e-07], "ang": 0.98711796}}, {"a": {"pos": [77.76955555, 5.6318763], "vel": [1.05491691, 0.0], "ang": 0.0}, "b": {"pos": [110.2983883, 7.87912996], "vel": [-4.796e-05, 1.205e-05], "ang": 0.0}, "c": {"pos": [96.86388163, 9.11575305], "vel": [-3.756e-05, -3.97e-06], "ang": 0.98712159}}, {"a": {"pos": [78.81517424, 5.63184635], "vel": [1.03568395, -0.0], "ang": 0.0}, "b": {"pos": [110.2985815, 7.87931085], "vel": [-0.00012528, 3.148e-05], "ang": 0.0}, "c": {"pos": [96.86403591, 9.11575109], "vel": [-9.81e-05, -1.034e-05], "ang": 0.98709998}}, {"a": {"pos": [79.83989806, 5.63212781], "vel": [1.01092351, 0.0], "ang": 0.0}, "b": {"pos": [110.29842115, 7.87946719], "vel": [0.00010559, -2.652e-05], "ang": 0.0}, "c": {"pos": [96.86407465, 9.11594989], "vel": [8.268e-05, 8.74e-06], "ang": 0.9870768}}, {"a": {"pos": [80.84270313, 5.63246539], "vel": [0.99319445, -0.0], "ang": 0.0}, "b": {"pos": [110.29844245, 7.87938102], "vel": [-4.59e-05, 1.155e-05], "ang": 0.0}, "c": {"pos": [96.86411117, 9.11576086], "vel": [-3.595e-05, -3.77e-06], "ang": 0.98708483}}]'
)


def _simulate():
    core = build_core()
    proc = PymunkParticleMovement(config=CONFIG, core=core)
    random.seed(2024)  # jitter uses the global random module
    particles = {k: dict(v) for k, v in INIT.items()}
    traj = []
    for _ in range(N_STEPS):
        particles = proc.update({"particles": particles}, interval=1.0)["particles"]
        traj.append({
            pid: {
                "pos": [rec["position"][0], rec["position"][1]],
                "vel": [rec["velocity"][0], rec["velocity"][1]],
                "ang": float(rec.get("angle", 0.0) or 0.0),
            } for pid, rec in particles.items()
        })
    return traj


def test_pymunk_delegation_is_a_viva_munk_process():
    """The engine really is viva-munk's: PymunkParticleMovement subclasses
    PymunkProcess and inherits its body-construction primitives."""
    from viva_munk.processes.multibody import PymunkProcess
    assert issubclass(PymunkParticleMovement, PymunkProcess)
    assert PymunkParticleMovement.build_circle_body is PymunkProcess.build_circle_body
    assert PymunkParticleMovement.build_segment_body is PymunkProcess.build_segment_body


def test_particle_trajectory_matches_golden():
    traj = _simulate()
    assert len(traj) == len(GOLDEN)
    for i, (got, gold) in enumerate(zip(traj, GOLDEN)):
        assert set(got) == set(gold), f"step {i}: id set drift"
        for pid in gold:
            for k in ("pos", "vel"):
                for g, h in zip(got[pid][k], gold[pid][k]):
                    assert math.isclose(g, h, rel_tol=1e-6, abs_tol=1e-7), (
                        f"{pid}.{k}[{i}] diverged: got {g!r}, golden {h!r}"
                    )
            assert math.isclose(got[pid]["ang"], gold[pid]["ang"], rel_tol=1e-6, abs_tol=1e-7)


def test_particle_qualitative_behavior():
    """Envelope the golden encodes: particles fall under gravity and settle; the
    segment rotates."""
    traj = _simulate()
    for pid in INIT:
        assert traj[-1][pid]["pos"][1] < INIT[pid]["position"][1]   # fell
        assert traj[-1][pid]["pos"][1] >= 0.0                        # above floor
    assert abs(traj[-1]["c"]["ang"] - INIT["c"]["angle"]) > 0.1      # segment rotated
