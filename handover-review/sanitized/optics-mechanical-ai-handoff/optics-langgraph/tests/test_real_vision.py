"""Tests for the read-only RealBenchObserver adapter (no live camera required)."""

from pathlib import Path

import pytest

from optics_graph.real_vision import (
    DEFAULT_MARKER_MAP,
    REAL_OBSERVABLE_SCHEMA,
    REAL_SOURCE,
    HikrobotConfig,
    RealBenchObserver,
    parse_marker_map,
)


def test_parse_marker_map_and_defaults():
    assert DEFAULT_MARKER_MAP == {21: "M1", 22: "M2", 4: "BS"}
    assert parse_marker_map("21=M1, 22=M2, 4=BS") == {21: "M1", 22: "M2", 4: "BS"}
    with pytest.raises(ValueError):
        parse_marker_map("invalid")
    with pytest.raises(ValueError):
        parse_marker_map("")


def test_real_bench_observer_on_synthetic_aruco_frame_when_cv2_available(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    w, h = 640, 480
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros((1, 5), dtype=np.float64)
    calib = tmp_path / "hik.npz"
    np.savez(calib, K=K, D=D, image_size=np.array([w, h]), rms_px=np.array(0.25))

    canvas = np.full((h, w, 3), 240, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for tag, x0, y0 in ((21, 80, 140), (22, 260, 140), (4, 440, 140)):
        marker = cv2.aruco.generateImageMarker(dictionary, tag, 120)
        canvas[y0:y0 + 120, x0:x0 + 120] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    class _StubSource:
        def capture(self):
            return canvas, {"camera_id": "global_cam", "model": "MV-CU120-10UC", "serial": "TEST"}

    observer = RealBenchObserver(
        HikrobotConfig(calib_path=calib, marker_map={21: "M1", 22: "M2", 4: "BS"}, marker_mm=96.5),
        hik_source=_StubSource(),
        now_fn=lambda: 1234.5,
    )
    obs = observer.observe({"seeded_object_id": "SHOULD_BE_IGNORED"})
    assert obs["schema_version"] == REAL_OBSERVABLE_SCHEMA
    assert obs["source"] == REAL_SOURCE
    assert obs["camera_measured"] is True
    assert obs["physical_verified"] is False
    assert obs["motions_sent"] == 0
    assert obs["frame_id"] == "hikrobot_camera"
    assert obs["calibration_id"].startswith("hik-calib-")
    assert sorted(p["object_id"] for p in obs["poses"]) == ["BS", "M1", "M2"]
    assert obs["missing_components"] == []
    assert "seeded_object_id" not in str(obs)

    # With BS (marker 4) as explicit frame origin, BS sits at [0, 0, 0].
    rel_observer = RealBenchObserver(
        HikrobotConfig(
            calib_path=calib, marker_map={21: "M1", 22: "M2", 4: "BS"},
            marker_mm=96.5, origin_marker_id=4,
        ),
        hik_source=_StubSource(),
        now_fn=lambda: 1234.5,
    )
    rel = rel_observer.observe()
    assert rel["frame_id"] == "marker_4"
    by_id = {p["object_id"]: p for p in rel["poses"]}
    assert by_id["BS"]["position_m"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)
