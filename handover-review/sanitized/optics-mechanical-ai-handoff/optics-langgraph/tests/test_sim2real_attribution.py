"""Adapter boundaries, mismatched beam rendering, and S-01R attribution."""

import math
from copy import deepcopy

import pytest

from optics_graph.adapters import LegacyBenchObserver
from optics_graph.algorithm_sim import ANGLE_LIMIT, SOURCE, AlgorithmServices
from optics_graph.beam_observables import nominal_columns, render_beam
from optics_graph.precision_recovery import attribute_fault, repair_evidence


def _poses():
    return {
        "A": {"position_m": [0.20, 0.10, 0.00], "yaw_rad": 0.0, "pitch_rad": 0.0},
        "B": {"position_m": [0.30, 0.10, 0.10], "yaw_rad": 0.0, "pitch_rad": 0.0},
        "C": {"position_m": [0.40, 0.20, 0.25], "yaw_rad": 0.0, "pitch_rad": 0.0},
    }


def _render(actual, nominal, **kwargs):
    options = {
        "seed": 7,
        "jacobian_scale": 1.05,
        "housing_offset_m": (5.0e-6, -5.0e-6),
        "pixel_m": 5.0e-6,
        "noise_std_m": 1.0e-6,
    }
    options.update(kwargs)
    return render_beam(actual, nominal, **options)


def test_default_observer_keeps_the_legacy_journal_shape_and_can_be_replaced(tmp_path):
    world = {"revision": 2, "current": {"A": {"position_m": [0.1, 0.2, 0.0], "yaw_rad": 0.3}}}
    observed = LegacyBenchObserver().observe(world)
    assert observed["schema_version"] == "algorithm-observation/v1"
    assert observed["source"] == SOURCE
    assert observed["camera_measured"] is False
    assert observed["world_revision"] == 2
    assert observed["observations"] == world["current"]
    assert observed["observations"] is not world["current"]

    class Marked:
        def observe(self, world):
            return {
                "schema_version": "algorithm-observation/v1",
                "source": SOURCE,
                "frame_id": "optical_table",
                "world_revision": world["revision"],
                "observations": {"marked": True},
                "camera_measured": False,
            }

    services = AlgorithmServices(tmp_path, ValueError, observer=Marked())
    state = {"algorithm_state": {"revision": 0, "current": {}}, "team_fault": None}
    services.vision(state, tmp_path, 2)
    written = (tmp_path / "prob0.json").read_text(encoding="utf-8")
    assert '"marked":true' in written or '"marked": true' in written


def test_mismatched_renderer_still_attributes_one_out_of_tolerance_owner():
    nominal = _poses()
    actual = deepcopy(nominal)
    actual["B"]["yaw_rad"] = 0.02
    diagnosis = attribute_fault(_render(actual, nominal), nominal, bindings_verified=True)
    assert diagnosis["status"] == "OWNER"
    assert diagnosis["repair_object_id"] == "B"
    assert diagnosis["separation"] >= 4.0
    assert "fringe_freq_cpm" not in nominal_columns(nominal)


def test_aliasing_camera_drift_and_coupled_faults_abstain():
    nominal = _poses()
    actual = deepcopy(nominal)
    actual["A"]["yaw_rad"] = 0.02
    aliased = _render(actual, nominal, noise_std_m=0.0, pixel_m=0.0, jacobian_scale=1.0,
                      housing_offset_m=(0.0, 0.0), seed=0)
    aliased["fringe"]["aliasing_guard_triggered"] = True
    aliased["fringe"]["fringe_freq_cpm"] = 1.0e12
    assert attribute_fault(aliased, nominal)["reason"] == "aliasing_guard"

    drift = _render(nominal, nominal, noise_std_m=0.0, pixel_m=0.0, jacobian_scale=1.0,
                    housing_offset_m=(0.0, 0.0), seed=0)
    for plane in drift["spot_planes"]:
        plane["centroid_m"][0] += 1.0e-3
    camera = attribute_fault(drift, nominal)
    assert camera["status"] == "INSUFFICIENT" and camera["reason"] == "camera_extrinsic"
    assert camera["repair_object_id"] is None

    coupled = deepcopy(nominal)
    coupled["A"]["yaw_rad"] = 0.001
    coupled["C"]["pitch_rad"] = 0.001
    both_small = attribute_fault(
        _render(coupled, nominal, noise_std_m=0.0, pixel_m=0.0, jacobian_scale=1.0,
                housing_offset_m=(0.0, 0.0), seed=1),
        nominal,
    )
    assert both_small["status"] == "INSUFFICIENT"
    assert both_small["reason"] == "coupled_within_tolerance"
    assert both_small["repair_object_id"] is None
    assert abs(0.001) < ANGLE_LIMIT

    twins = _poses()
    twins["C"]["position_m"][2] = twins["B"]["position_m"][2]
    moved = deepcopy(twins)
    moved["B"]["yaw_rad"] = 0.02
    ambiguous = attribute_fault(
        render_beam(moved, twins, seed=0, jacobian_scale=1.0, housing_offset_m=(0.0, 0.0),
                    pixel_m=0.0, noise_std_m=0.0),
        twins,
    )
    assert ambiguous["status"] == "INSUFFICIENT" and ambiguous["reason"] == "separation"


def test_two_over_tolerance_owners_do_not_authorize_two_repairs():
    nominal = _poses()
    actual = deepcopy(nominal)
    actual["A"]["yaw_rad"] = 0.02
    actual["C"]["pitch_rad"] = 0.02
    diagnosis = attribute_fault(
        render_beam(actual, nominal, seed=0, jacobian_scale=1.0, housing_offset_m=(0.0, 0.0),
                    pixel_m=0.0, noise_std_m=0.0),
        nominal,
    )
    assert diagnosis["status"] == "INSUFFICIENT"
    assert diagnosis["repair_object_id"] is None
    assert diagnosis["reason"] == "coupled_over_tolerance"


def test_unbound_evidence_and_nonzero_noise_keep_legacy_failure_routing():
    assert attribute_fault({"fringe": {}, "spot_planes": []}, _poses(), bindings_verified=False)["reason"] == "unbound"
    noisy = {
        "bindings_verified": True,
        "added_sensor_noise": {"rgb_std_8bit": 1.5, "optical_std": 0.2},
        "failure": "COARSE_OPTICAL_ARMS: bench",
    }
    agent, proposal = repair_evidence(noisy, [])
    assert agent == "precision_optics_agent"
    assert proposal["failure_code"] == "COARSE_OPTICAL_ARMS"
    assert repair_evidence({**noisy, "bindings_verified": False}, []) == (None, None)


def test_a_quiet_bench_is_healthy_and_variance_is_an_input():
    nominal = _poses()
    quiet = render_beam(nominal, nominal, seed=3, jacobian_scale=1.0, housing_offset_m=(0.0, 0.0),
                        pixel_m=0.0, noise_std_m=1.0e-6)
    diagnosis = attribute_fault(quiet, nominal, centroid_variance_m2=2.5e-9)
    assert diagnosis["status"] == "HEALTHY" and diagnosis["reason"] == "healthy"
    assert diagnosis["repair_object_id"] is None
    moved = deepcopy(nominal)
    moved["B"]["yaw_rad"] = 0.02
    loud = _render(moved, nominal)
    owned = attribute_fault(loud, nominal, centroid_variance_m2=2.5e-9)
    assert owned["repair_object_id"] == "B"


def test_upstream_plane_has_no_angular_lever():
    from optics_graph.beam_observables import _angular_gain

    assert _angular_gain(0.05, 0.10) == 0.0
    assert _angular_gain(0.30, 0.10) == pytest.approx(0.40)


def test_fringe_frequency_crosses_the_two_plane_nyquist_guard():
    nominal = _poses()
    actual = deepcopy(nominal)
    actual["A"]["yaw_rad"] = 0.2
    quiet = render_beam(nominal, nominal, pixel_m=5.0e-6, noise_std_m=0.0)
    loud = render_beam(actual, nominal, pixel_m=5.0e-6, noise_std_m=0.0)
    assert quiet["fringe"]["aliasing_guard_triggered"] is False
    assert loud["fringe"]["aliasing_guard_triggered"] is True
    assert loud["fringe"]["fringe_freq_cpm"] > quiet["fringe"]["fringe_freq_cpm"]
    assert math.isfinite(loud["fringe"]["fringe_freq_cpm"])
