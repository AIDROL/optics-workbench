"""Read-only real-camera BenchObserver for Hikrobot ArUco pose + D435 laser spot.

Zero robot motion occurs here. Synthetic offline runs keep camera_measured=False;
only verified frames from real camera backends set camera_measured=True.
Never guesses a camera-to-table transform: without a calibrated extrinsic matrix
or explicit origin marker, poses stay explicitly labeled frame_id="hikrobot_camera".
"""

from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from typing import Callable, Protocol

DEFAULT_MARKER_MAP: dict[int, str] = {
    21: "M1",
    22: "M2",
    4: "BS",
}
DEFAULT_MARKER_MM = 96.5
REAL_OBSERVABLE_SCHEMA = "real-bench-observable/v1"
REAL_SOURCE = "real_cameras_v1"
SCREENS: dict[str, tuple[float, float]] = {"S": (50.0, 10.0), "M": (75.0, 15.0), "L": (100.0, 20.0)}
EXPECTED_SCREEN_IDS = (0, 1, 2, 3)
SPOT_MIN_CONTRAST = 12.0


class FrameSource(Protocol):
    def capture(self) -> tuple[object, dict]: ...


@dataclass(frozen=True)
class HikrobotConfig:
    calib_path: Path
    marker_map: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_MARKER_MAP))
    marker_mm: float = DEFAULT_MARKER_MM
    expected_serial: str | None = None
    exposure_us: float | None = 30_000.0
    origin_marker_id: int | None = None


@dataclass(frozen=True)
class D435Config:
    screen_model: str = "M"
    calib_path: Path | None = None
    expected_serial: str | None = None
    width: int = 1280
    height: int = 720
    fps: int = 30
    pixels: int = 600


def calibration_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _require_cv_np():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Real-camera vision requires opencv-contrib-python and numpy (use .venv-vision)."
        ) from exc
    return cv2, np


# ---- ArUco pose math (matching ArUco_Vision/Main/detect_aruco_pose.py) -------

def _marker_points_mm(length_mm: float):
    _cv2, np = _require_cv_np()
    h = float(length_mm) / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)


def _estimate_marker_pose(points, corners, K, D):
    cv2, np = _require_cv_np()
    pixels = corners.reshape(4, 2).astype(np.float64)
    best = None
    for method in (cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_ITERATIVE):
        _, rotations, translations, _ = cv2.solvePnPGeneric(points, pixels, K, D, flags=method)
        for rvec, tvec in zip(rotations, translations):
            if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                continue
            R, _ = cv2.Rodrigues(rvec)
            if np.min((points @ R.T + tvec.ravel())[:, 2]) <= 0.0:
                continue
            projected, _ = cv2.projectPoints(points, rvec, tvec, K, D)
            residual = projected.reshape(4, 2) - pixels
            rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
            if math.isfinite(rms) and (best is None or rms < best[2]):
                best = (rvec, tvec, rms)
    return best


def _camera_euler_rad(R) -> tuple[float, float, float]:
    _cv2, np = _require_cv_np()
    delta = R @ np.diag([1.0, -1.0, -1.0])
    horizontal = float(np.hypot(delta[0, 0], delta[1, 0]))
    pitch = float(np.arctan2(-delta[2, 0], horizontal))
    if horizontal > 1e-8:
        roll = float(np.arctan2(delta[2, 1], delta[2, 2]))
        yaw = float(np.arctan2(delta[1, 0], delta[0, 0]))
    else:
        roll = float(np.arctan2(-delta[1, 2], delta[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def load_hik_calibration(path: Path) -> tuple[object, object, tuple[int, int], float, str]:
    _cv2, np = _require_cv_np()
    if not path.is_file():
        raise FileNotFoundError(f"Hikrobot calibration file not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        K = np.asarray(data["K"], dtype=np.float64)
        D = np.asarray(data["D"], dtype=np.float64)
        size = tuple(int(v) for v in data["image_size"].ravel())
        rms = float(data["rms_px"].item()) if "rms_px" in data else 0.0
    if K.shape != (3, 3) or len(size) != 2 or min(size) <= 0:
        raise ValueError("Invalid Hikrobot calibration K or image_size")
    return K, D, size, rms, calibration_digest(path)


def detect_aruco_components(frame, config: HikrobotConfig, *, K, D, calib_size: tuple[int, int]) -> dict:
    cv2, np = _require_cv_np()
    if config.marker_mm <= 0 or not math.isfinite(config.marker_mm):
        raise ValueError("marker_mm must be positive and finite")
    height, width = frame.shape[:2]
    if (width, height) != calib_size:
        raise ValueError(f"Frame size {(width, height)} does not match calibration size {calib_size}")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(gray)
    points = _marker_points_mm(config.marker_mm)
    focal = float(0.5 * (K[0, 0] + K[1, 1]))

    raw_poses: dict[int, tuple[object, object, float]] = {}
    unmapped_ids: list[int] = []
    for quad, raw_tag in zip(corners, ids.ravel() if ids is not None else []):
        tag = int(raw_tag)
        pose = _estimate_marker_pose(points, quad, K, D)
        if pose is None:
            continue
        if tag in config.marker_map or tag == config.origin_marker_id:
            raw_poses[tag] = pose
        else:
            unmapped_ids.append(tag)

    frame_id = "hikrobot_camera"
    origin_R = None
    origin_t_m = None
    if config.origin_marker_id is not None:
        if config.origin_marker_id not in raw_poses:
            raise ValueError(f"Origin marker ID {config.origin_marker_id} not visible in frame")
        rvec0, tvec0, _ = raw_poses[config.origin_marker_id]
        origin_R, _ = cv2.Rodrigues(rvec0)
        origin_t_m = tvec0.ravel() / 1000.0
        frame_id = f"marker_{config.origin_marker_id}"

    components = []
    missing = []
    for marker_id, object_id in sorted(config.marker_map.items(), key=lambda kv: kv[1]):
        if marker_id not in raw_poses:
            missing.append({"marker_id": marker_id, "object_id": object_id})
            continue
        rvec, tvec, rms_px = raw_poses[marker_id]
        R, _ = cv2.Rodrigues(rvec)
        pos_m = tvec.ravel() / 1000.0
        z_m = float(pos_m[2])
        if origin_R is not None and origin_t_m is not None:
            pos_out = origin_R.T @ (pos_m - origin_t_m)
            R_rel = origin_R.T @ R
            roll, pitch, yaw = _camera_euler_rad(R_rel @ np.diag([1.0, -1.0, -1.0]))
        else:
            pos_out = pos_m
            roll, pitch, yaw = _camera_euler_rad(R)
        # Propagate pixel reprojection RMS to metric position/angle variance lower bound.
        sigma_pos_m = max(1e-4, (max(rms_px, 0.1) * z_m) / focal)
        sigma_ang_rad = max(math.radians(0.05), sigma_pos_m / (config.marker_mm / 1000.0))
        components.append({
            "object_id": object_id,
            "marker_id": marker_id,
            "position_m": [round(float(v), 6) for v in pos_out],
            "roll_rad": round(float(roll), 6),
            "pitch_rad": round(float(pitch), 6),
            "yaw_rad": round(float(yaw), 6),
            "position_cov_m2": float(sigma_pos_m ** 2),
            "angle_cov_rad2": float(sigma_ang_rad ** 2),
            "reprojection_rms_px": round(float(rms_px), 4),
        })

    return {
        "frame_id": frame_id,
        "poses": components,
        "missing_components": missing,
        "unmapped_marker_ids": sorted(set(unmapped_ids)),
    }


# ---- D435 laser screen rectification & spot centroid -------------------------

def _screen_template_points(model: str, pixels: int):
    _cv2, np = _require_cv_np()
    side, marker = SCREENS[model]
    near, far = 3.0, side - 3.0 - marker
    origins = np.float32([(near, near), (far, near), (far, far), (near, far)])
    offsets = np.float32([(0.0, 0.0), (marker, 0.0), (marker, marker), (0.0, marker)])
    return ((origins[:, None] + offsets) * ((pixels - 1) / side)).reshape(16, 2)


def detect_laser_spot(frame, model: str = "M", pixels: int = 600) -> dict:
    cv2, np = _require_cv_np()
    if model not in SCREENS:
        raise ValueError(f"Unknown screen model {model!r}; expected one of {tuple(SCREENS)}")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {"tracked": False, "status": "No screen markers", "spot_m": None}
    flat_ids = ids.ravel()
    pts = []
    for marker_id in EXPECTED_SCREEN_IDS:
        matches = np.flatnonzero(flat_ids == marker_id)
        if len(matches) > 1:
            return {"tracked": False, "status": f"Duplicate ID {marker_id}", "spot_m": None}
        if len(matches) == 0:
            return {"tracked": False, "status": f"Missing ID {marker_id}", "spot_m": None}
        pts.append(corners[matches[0]].reshape(4, 2))
    observed = np.concatenate(pts)
    target = _screen_template_points(model, pixels)
    H, _ = cv2.findHomography(target, observed, 0)
    if H is None or not np.isfinite(H).all():
        return {"tracked": False, "status": "Invalid homography", "spot_m": None}
    projected = cv2.perspectiveTransform(target.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - observed, axis=1)
    if not np.isfinite(errors).all() or float(errors.max()) > 3.0:
        return {"tracked": False, "status": "Layout mismatch", "spot_m": None}
    end = pixels - 1
    outline = np.float32([(0, 0), (end, 0), (end, end), (0, end)]).reshape(-1, 1, 2)
    outline = cv2.perspectiveTransform(outline, H)
    if not cv2.isContourConvex(outline) or cv2.contourArea(outline, oriented=True) <= 0:
        return {"tracked": False, "status": "Invalid screen outline", "spot_m": None}
    front = cv2.warpPerspective(frame, H, (pixels, pixels), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    gray = cv2.cvtColor(front, cv2.COLOR_BGR2GRAY)
    side, marker = SCREENS[model]
    scale = (gray.shape[1] - 1) / side
    margin = int(math.ceil((3.0 + marker) * scale))
    roi = gray[margin:-margin, margin:-margin].astype(np.float32)
    bg = float(np.median(roi))
    signal = roi - bg
    mad = float(np.median(np.abs(signal)))
    threshold = max(SPOT_MIN_CONTRAST, 6.0 * 1.4826 * mad)
    count, labels = cv2.connectedComponents((signal > threshold).astype(np.uint8))
    if count <= 1:
        return {"tracked": True, "status": "No spot", "spot_m": None}
    area = np.bincount(labels.ravel(), minlength=count)
    flux = np.bincount(labels.ravel(), weights=signal.ravel(), minlength=count)
    flux[0] = 0.0
    flux[area < 3] = 0.0
    best = int(np.argmax(flux))
    if flux[best] <= 0.0:
        return {"tracked": True, "status": "No spot", "spot_m": None}
    v, u = np.nonzero(labels == best)
    weights = signal[v, u]
    x_px = margin + float(np.average(u, weights=weights))
    y_px = margin + float(np.average(v, weights=weights))
    origin = (gray.shape[1] - 1) / 2.0
    x_mm = (x_px - origin) / scale
    y_mm = (origin - y_px) / scale
    radius_px = math.sqrt(float(area[best]) / math.pi)
    return {
        "tracked": True,
        "status": "Tracking",
        "screen_model": model,
        "spot_m": {
            "centroid_m": [round(x_mm / 1000.0, 6), round(y_mm / 1000.0, 6)],
            "radius_m": round((radius_px / scale) / 1000.0, 6),
        },
    }


# ---- Hardware camera backends ------------------------------------------------

class AravisHikrobotSource:
    """macOS/Linux USB3 Vision capture via libaravis-0.8."""

    def __init__(self, *, exposure_us: float | None = 30_000.0, expected_serial: str | None = None,
                 aravis_lib: str = "/opt/homebrew/opt/aravis/lib/libaravis-0.8.dylib",
                 gobject_lib: str = "/opt/homebrew/opt/glib/lib/libgobject-2.0.dylib"):
        self.exposure_us = exposure_us
        self.expected_serial = expected_serial
        self.aravis_lib = aravis_lib
        self.gobject_lib = gobject_lib

    def capture(self) -> tuple[object, dict]:
        cv2, np = _require_cv_np()
        lib = ct.CDLL(self.aravis_lib)
        gobj = ct.CDLL(self.gobject_lib)

        lib.arv_camera_new.argtypes = [ct.c_char_p, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_new.restype = ct.c_void_p
        lib.arv_camera_get_model_name.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_get_model_name.restype = ct.c_char_p
        lib.arv_camera_get_device_serial_number.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_get_device_serial_number.restype = ct.c_char_p
        lib.arv_camera_get_pixel_format_as_string.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_get_pixel_format_as_string.restype = ct.c_char_p
        lib.arv_camera_set_exposure_time.argtypes = [ct.c_void_p, ct.c_double, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_get_exposure_time.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_get_exposure_time.restype = ct.c_double
        lib.arv_camera_acquisition.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_void_p)]
        lib.arv_camera_acquisition.restype = ct.c_void_p
        lib.arv_buffer_get_status.argtypes = [ct.c_void_p]
        lib.arv_buffer_get_status.restype = ct.c_int
        lib.arv_buffer_get_image_width.argtypes = [ct.c_void_p]
        lib.arv_buffer_get_image_width.restype = ct.c_int
        lib.arv_buffer_get_image_height.argtypes = [ct.c_void_p]
        lib.arv_buffer_get_image_height.restype = ct.c_int
        lib.arv_buffer_get_data.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        lib.arv_buffer_get_data.restype = ct.c_void_p
        gobj.g_object_unref.argtypes = [ct.c_void_p]

        err = ct.c_void_p(None)
        cam = lib.arv_camera_new(None, ct.byref(err))
        if not cam:
            raise RuntimeError("No USB3 Vision / Hikrobot camera detected via Aravis")
        try:
            model = lib.arv_camera_get_model_name(cam, ct.byref(err)).decode()
            serial = lib.arv_camera_get_device_serial_number(cam, ct.byref(err)).decode()
            if self.expected_serial and serial != self.expected_serial:
                raise ValueError(f"Hikrobot serial {serial} does not match expected {self.expected_serial}")
            if self.exposure_us is not None:
                lib.arv_camera_set_exposure_time(cam, float(self.exposure_us), ct.byref(err))
            pixfmt = lib.arv_camera_get_pixel_format_as_string(cam, ct.byref(err)).decode()
            exposure = float(lib.arv_camera_get_exposure_time(cam, ct.byref(err)))
            buf = lib.arv_camera_acquisition(cam, 2_000_000, ct.byref(err))
            if not buf:
                raise RuntimeError("Hikrobot frame acquisition timed out")
            try:
                if lib.arv_buffer_get_status(buf) != 0:
                    raise RuntimeError(f"Hikrobot buffer error status={lib.arv_buffer_get_status(buf)}")
                width = int(lib.arv_buffer_get_image_width(buf))
                height = int(lib.arv_buffer_get_image_height(buf))
                size = ct.c_size_t(0)
                ptr = lib.arv_buffer_get_data(buf, ct.byref(size))
                raw = np.ctypeslib.as_array(ct.cast(ptr, ct.POINTER(ct.c_ubyte)), shape=(size.value,)).copy()
            finally:
                gobj.g_object_unref(buf)
        finally:
            gobj.g_object_unref(cam)

        conversions = {
            "BayerRG8": (1, cv2.COLOR_BayerRGGB2BGR),
            "BayerBG8": (1, cv2.COLOR_BayerBGGR2BGR),
            "BayerGR8": (1, cv2.COLOR_BayerGRBG2BGR),
            "BayerGB8": (1, cv2.COLOR_BayerGBRG2BGR),
            "Mono8": (1, cv2.COLOR_GRAY2BGR),
            "RGB8": (3, cv2.COLOR_RGB2BGR),
            "BGR8": (3, None),
        }
        if pixfmt not in conversions:
            raise ValueError(f"Unsupported Hikrobot pixel format: {pixfmt}")
        channels, conv = conversions[pixfmt]
        image = raw.reshape((height, width) if channels == 1 else (height, width, channels))
        bgr = image if conv is None else cv2.cvtColor(image, conv)
        return bgr, {
            "camera_id": "global_cam",
            "model": model,
            "serial": serial,
            "pixel_format": pixfmt,
            "width": width,
            "height": height,
            "exposure_us": exposure,
        }


class LibrealsenseD435Source:
    """RealSense D435 RGB capture via librealsense2 shared library (needs root on macOS)."""

    def __init__(self, config: D435Config,
                 lib_path: str = "/opt/homebrew/opt/librealsense/lib/librealsense2.dylib",
                 header_path: str = "/opt/homebrew/opt/librealsense/include/librealsense2/rs.h"):
        self.config = config
        self.lib_path = lib_path
        self.header_path = header_path

    def _api_version(self) -> int:
        header = Path(self.header_path)
        if header.is_file():
            text = header.read_text(encoding="utf-8", errors="ignore")
            maj = int(re.search(r"#define\s+RS2_API_MAJOR_VERSION\s+(\d+)", text).group(1))
            min_ = int(re.search(r"#define\s+RS2_API_MINOR_VERSION\s+(\d+)", text).group(1))
            pat = int(re.search(r"#define\s+RS2_API_PATCH_VERSION\s+(\d+)", text).group(1))
            return maj * 10000 + min_ * 100 + pat
        return 25902

    def capture(self) -> tuple[object, dict]:
        _cv2, np = _require_cv_np()
        lib = ct.CDLL(self.lib_path)
        err = ct.c_void_p(None)

        def check(op: str):
            if err.value:
                lib.rs2_get_error_message.argtypes = [ct.c_void_p]
                lib.rs2_get_error_message.restype = ct.c_char_p
                msg = lib.rs2_get_error_message(err.value).decode("utf-8", errors="replace")
                lib.rs2_free_error.argtypes = [ct.c_void_p]
                lib.rs2_free_error(err.value)
                err.value = None
                raise RuntimeError(f"RealSense {op}: {msg}")

        lib.rs2_create_context.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p)]
        lib.rs2_create_context.restype = ct.c_void_p
        lib.rs2_delete_context.argtypes = [ct.c_void_p]
        lib.rs2_create_pipeline.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_create_pipeline.restype = ct.c_void_p
        lib.rs2_delete_pipeline.argtypes = [ct.c_void_p]
        lib.rs2_create_config.argtypes = [ct.POINTER(ct.c_void_p)]
        lib.rs2_create_config.restype = ct.c_void_p
        lib.rs2_delete_config.argtypes = [ct.c_void_p]
        lib.rs2_config_enable_stream.argtypes = [
            ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p),
        ]
        lib.rs2_pipeline_start_with_config.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_pipeline_start_with_config.restype = ct.c_void_p
        lib.rs2_pipeline_stop.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_delete_pipeline_profile.argtypes = [ct.c_void_p]
        lib.rs2_pipeline_wait_for_frames.argtypes = [ct.c_void_p, ct.c_uint, ct.POINTER(ct.c_void_p)]
        lib.rs2_pipeline_wait_for_frames.restype = ct.c_void_p
        lib.rs2_extract_frame.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_void_p)]
        lib.rs2_extract_frame.restype = ct.c_void_p
        lib.rs2_get_frame_width.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_get_frame_width.restype = ct.c_int
        lib.rs2_get_frame_height.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_get_frame_height.restype = ct.c_int
        lib.rs2_get_frame_data.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        lib.rs2_get_frame_data.restype = ct.c_void_p
        lib.rs2_release_frame.argtypes = [ct.c_void_p]

        ctx = lib.rs2_create_context(self._api_version(), ct.byref(err))
        check("create_context")
        pipe = lib.rs2_create_pipeline(ctx, ct.byref(err))
        check("create_pipeline")
        cfg = lib.rs2_create_config(ct.byref(err))
        check("create_config")
        prof = None
        try:
            # RS2_STREAM_COLOR=2, RS2_FORMAT_BGR8=6
            lib.rs2_config_enable_stream(
                cfg, 2, 0, self.config.width, self.config.height, 6, self.config.fps, ct.byref(err),
            )
            check("enable_stream")
            prof = lib.rs2_pipeline_start_with_config(pipe, cfg, ct.byref(err))
            check("pipeline_start")
            bgr = None
            for _ in range(8):
                frames = lib.rs2_pipeline_wait_for_frames(pipe, 5000, ct.byref(err))
                check("wait_for_frames")
                try:
                    f = lib.rs2_extract_frame(frames, 0, ct.byref(err))
                    check("extract_frame")
                    try:
                        fw = int(lib.rs2_get_frame_width(f, ct.byref(err)))
                        fh = int(lib.rs2_get_frame_height(f, ct.byref(err)))
                        ptr = lib.rs2_get_frame_data(f, ct.byref(err))
                        check("get_frame_data")
                        bgr = np.ctypeslib.as_array(
                            ct.cast(ptr, ct.POINTER(ct.c_ubyte)), shape=(fh, fw, 3),
                        ).copy()
                    finally:
                        lib.rs2_release_frame(f)
                finally:
                    lib.rs2_release_frame(frames)
        finally:
            if prof:
                lib.rs2_pipeline_stop(pipe, ct.byref(err))
                lib.rs2_delete_pipeline_profile(prof)
            lib.rs2_delete_config(cfg)
            lib.rs2_delete_pipeline(pipe)
            lib.rs2_delete_context(ctx)

        return bgr, {
            "camera_id": "wrist_cam",
            "model": "Intel RealSense D435",
            "serial": self.config.expected_serial,
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
        }


class PyrealsenseD435Source:
    """RealSense D435 RGB capture via pyrealsense2 (Windows/Linux lab hosts)."""

    def __init__(self, config: D435Config):
        self.config = config

    def capture(self) -> tuple[object, dict]:
        _cv2, np = _require_cv_np()
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 is not installed") from exc
        pipeline = rs.pipeline()
        cfg = rs.config()
        if self.config.expected_serial:
            cfg.enable_device(self.config.expected_serial)
        cfg.enable_stream(rs.stream.color, self.config.width, self.config.height, rs.format.bgr8, self.config.fps)
        pipeline.start(cfg)
        try:
            bgr = None
            for _ in range(8):
                color = pipeline.wait_for_frames(5000).get_color_frame()
                if color:
                    bgr = np.asanyarray(color.get_data()).copy()
            if bgr is None:
                raise RuntimeError("RealSense D435 returned no RGB frame")
        finally:
            pipeline.stop()
        return bgr, {
            "camera_id": "wrist_cam",
            "model": "Intel RealSense D435",
            "serial": self.config.expected_serial,
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
        }


def _default_d435_source(config: D435Config) -> FrameSource:
    try:
        import pyrealsense2  # noqa: F401
        return PyrealsenseD435Source(config)
    except ImportError:
        return LibrealsenseD435Source(config)


# ---- RealBenchObserver (implements adapters.BenchObserver) -------------------

class RealBenchObserver:
    """Read-only multi-camera observer producing camera_measured=True observations."""

    def __init__(
        self,
        hik_config: HikrobotConfig,
        *,
        d435_config: D435Config | None = None,
        hik_source: FrameSource | None = None,
        d435_source: FrameSource | None = None,
        now_fn: Callable[[], float] = time.time,
    ):
        self.hik_config = hik_config
        self.d435_config = d435_config
        self.hik_source = hik_source or AravisHikrobotSource(
            exposure_us=hik_config.exposure_us,
            expected_serial=hik_config.expected_serial,
        )
        self.d435_source = d435_source or (_default_d435_source(d435_config) if d435_config else None)
        self.now_fn = now_fn
        self._K, self._D, self._calib_size, self._calib_rms, self._calib_sha = load_hik_calibration(
            hik_config.calib_path,
        )

    @property
    def calibration_id(self) -> str:
        return f"hik-calib-{self._calib_sha[:12]}"

    def observe(self, world: dict | None = None) -> dict:
        del world  # Real camera observation never reads hidden simulated world state.
        frame, hik_meta = self.hik_source.capture()
        aruco = detect_aruco_components(
            frame, self.hik_config, K=self._K, D=self._D, calib_size=self._calib_size,
        )

        laser = {"status": "disabled", "tracked": False, "spot_m": None}
        d435_meta = None
        if self.d435_source is not None and self.d435_config is not None:
            try:
                d435_frame, d435_meta = self.d435_source.capture()
                laser = detect_laser_spot(
                    d435_frame, model=self.d435_config.screen_model, pixels=self.d435_config.pixels,
                )
            except Exception as exc:
                laser = {"status": f"unavailable: {exc}", "tracked": False, "spot_m": None}

        return {
            "schema_version": REAL_OBSERVABLE_SCHEMA,
            "source": REAL_SOURCE,
            "camera_measured": True,
            "physical_verified": False,
            "motions_sent": 0,
            "captured_at": round(float(self.now_fn()), 3),
            "frame_id": aruco["frame_id"],
            "calibration_id": self.calibration_id,
            "calibration_sha256": self._calib_sha,
            "calibration_rms_px": self._calib_rms,
            "cameras": {
                "global_cam": hik_meta,
                "wrist_cam": d435_meta,
            },
            "poses": aruco["poses"],
            "missing_components": aruco["missing_components"],
            "unmapped_marker_ids": aruco["unmapped_marker_ids"],
            "laser_screen": laser,
        }


def parse_marker_map(spec: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for entry in spec.split(","):
        item = entry.strip()
        if not item:
            continue
        left, sep, right = item.partition("=")
        if not sep or not right.strip():
            raise ValueError(f"Invalid marker mapping entry: {item!r} (expected ID=NAME)")
        mapping[int(left.strip())] = right.strip()
    if not mapping:
        raise ValueError("marker_map cannot be empty")
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only live capture via RealBenchObserver (zero motion).")
    parser.add_argument("--hik-calib", required=True, type=Path, help="Path to Hikrobot camera_calibration.npz")
    parser.add_argument("--hik-serial", default=None, help="Expected Hikrobot serial number")
    parser.add_argument("--marker-mm", type=float, default=DEFAULT_MARKER_MM, help="ArUco outer black border size (mm)")
    parser.add_argument("--marker-map", default="21=M1,22=M2,4=BS", help="Comma-separated ID=OBJECT_ID map")
    parser.add_argument("--origin-marker", type=int, default=None, help="Optional fixed ArUco ID as frame origin")
    parser.add_argument("--exposure-us", type=float, default=30_000.0, help="Hikrobot manual exposure (us)")
    parser.add_argument("--enable-d435", action="store_true", help="Also capture D435 RGB laser screen")
    parser.add_argument("--screen", choices=tuple(SCREENS), default="M", help="D435 laser screen size (S/M/L)")
    args = parser.parse_args(argv)

    hik_cfg = HikrobotConfig(
        calib_path=args.hik_calib,
        marker_map=parse_marker_map(args.marker_map),
        marker_mm=args.marker_mm,
        expected_serial=args.hik_serial,
        exposure_us=args.exposure_us,
        origin_marker_id=args.origin_marker,
    )
    d435_cfg = D435Config(screen_model=args.screen) if args.enable_d435 else None
    observer = RealBenchObserver(hik_cfg, d435_config=d435_cfg)
    print(json.dumps(observer.observe(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
