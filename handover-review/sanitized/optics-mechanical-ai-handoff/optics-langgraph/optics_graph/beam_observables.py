"""Deterministic paraxial spot and fringe observables.

The nominal Jacobian used for attribution is not the mismatched renderer.
"""

from __future__ import annotations

import math
import random

from .algorithm_sim import angle_delta

PLANE_Z_M = (0.05, 0.15, 0.30)
PIXEL_M = 5.0e-6
FRINGE_WAVELENGTH_M = 550e-9
F6 = "F6"


def _pitch(pose: dict) -> float:
    return float(pose.get("pitch_rad", 0.0))


def _quantize(value: float, pixel_m: float) -> float:
    if pixel_m <= 0:
        return value
    return round(value / pixel_m) * pixel_m


def _angular_gain(z_plane: float, z_comp: float) -> float:
    return math.exp(-((z_plane - z_comp) / 0.08) ** 2)


def plane_shifts(actual: dict, nominal: dict, planes=PLANE_Z_M, *, scale: float = 1.0,
                 housing_offset_m=(0.0, 0.0)) -> list[tuple[float, float]]:
    shifts = []
    hx, hy = housing_offset_m
    for z_plane in planes:
        cx = cy = 0.0
        for object_id, nom in nominal.items():
            act = actual[object_id]
            dx = (float(act["position_m"][0]) + hx) - float(nom["position_m"][0])
            dy = (float(act["position_m"][1]) + hy) - float(nom["position_m"][1])
            gain = _angular_gain(z_plane, float(nom["position_m"][2]))
            yaw = angle_delta(float(act["yaw_rad"]), float(nom["yaw_rad"]))
            pitch = angle_delta(_pitch(act), _pitch(nom))
            cx += scale * (dx + gain * yaw)
            cy += scale * (dy + gain * pitch)
        shifts.append((cx, cy))
    return shifts


def _base_centroid(nominal: dict) -> tuple[float, float]:
    if not nominal:
        return (0.0, 0.0)
    count = len(nominal)
    return (
        sum(float(pose["position_m"][0]) for pose in nominal.values()) / count,
        sum(float(pose["position_m"][1]) for pose in nominal.values()) / count,
    )


def fringe_summary(actual: dict, nominal: dict, planes=PLANE_Z_M, *, pixel_m: float = PIXEL_M) -> dict:
    tilt = 0.0
    for object_id, nom in nominal.items():
        act = actual[object_id]
        yaw = abs(angle_delta(float(act["yaw_rad"]), float(nom["yaw_rad"])))
        pitch = abs(angle_delta(_pitch(act), _pitch(nom)))
        tilt = max(tilt, math.hypot(yaw, pitch))
    freq = tilt / FRINGE_WAVELENGTH_M
    pixel_nyquist = 0.5 / pixel_m if pixel_m > 0 else math.inf
    triggered = len(planes) < 2 or freq > pixel_nyquist
    if triggered:
        visibility = 0.0
    elif pixel_nyquist == math.inf:
        visibility = 1.0
    else:
        visibility = 1.0 / (1.0 + freq / pixel_nyquist)
    return {
        "visibility": visibility,
        "fringe_freq_cpm": freq,
        "aliasing_guard_triggered": triggered,
    }


def render_beam(actual: dict, nominal: dict, *, planes=PLANE_Z_M, seed: int = 0,
                jacobian_scale: float = 1.0, housing_offset_m=(0.0, 0.0), pixel_m: float = 0.0,
                noise_std_m: float = 0.0) -> dict:
    rng = random.Random(seed)
    base_x, base_y = _base_centroid(nominal)
    shifts = plane_shifts(
        actual, nominal, planes, scale=jacobian_scale, housing_offset_m=housing_offset_m,
    )
    spots = []
    for z_plane, (cx, cy) in zip(planes, shifts):
        noise_x = rng.gauss(0.0, noise_std_m) if noise_std_m else 0.0
        noise_y = rng.gauss(0.0, noise_std_m) if noise_std_m else 0.0
        spots.append({
            "z_m": float(z_plane),
            "centroid_m": [
                _quantize(base_x + cx + noise_x, pixel_m),
                _quantize(base_y + cy + noise_y, pixel_m),
            ],
            "radius_m": 1.0e-3 * (1.0 + float(z_plane)),
        })
    return {"spot_planes": spots, "fringe": fringe_summary(actual, nominal, planes, pixel_m=pixel_m or PIXEL_M)}


def nominal_columns(nominal: dict, planes=PLANE_Z_M) -> dict[str, list[list[float]]]:
    """Yaw and pitch columns per component, plus F6 common-mode camera columns."""
    columns = {}
    for object_id, pose in nominal.items():
        z_comp = float(pose["position_m"][2])
        yaw = []
        pitch = []
        for z_plane in planes:
            gain = _angular_gain(z_plane, z_comp)
            yaw.extend((gain, 0.0))
            pitch.extend((0.0, gain))
        columns[object_id] = [yaw, pitch]
    camera_x = []
    camera_y = []
    for _z in planes:
        camera_x.extend((1.0, 0.0))
        camera_y.extend((0.0, 1.0))
    columns[F6] = [camera_x, camera_y]
    return columns


def measurement_vector(spot_planes: list[dict], nominal: dict) -> list[float]:
    base_x, base_y = _base_centroid(nominal)
    values = []
    for plane in spot_planes:
        values.append(float(plane["centroid_m"][0]) - base_x)
        values.append(float(plane["centroid_m"][1]) - base_y)
    return values


def fit_columns(measurement: list[float], columns: list[list[float]], variance: float) -> tuple[list[float], float]:
    if variance <= 0 or not math.isfinite(variance):
        raise ValueError("centroid variance must be a positive finite number")
    width = len(columns)
    if width == 0:
        chi2 = sum(value * value / variance for value in measurement)
        return [], chi2
    normal = [[0.0 for _ in range(width)] for _ in range(width)]
    rhs = [0.0 for _ in range(width)]
    for row in range(width):
        for col in range(width):
            normal[row][col] = sum(
                columns[row][index] * columns[col][index] for index in range(len(measurement))
            ) / variance
            if row == col:
                normal[row][col] += 1e-12
        rhs[row] = sum(columns[row][index] * measurement[index] for index in range(len(measurement))) / variance
    beta = _solve(normal, rhs)
    chi2 = 0.0
    for index, value in enumerate(measurement):
        predicted = sum(beta[col] * columns[col][index] for col in range(width))
        residual = value - predicted
        chi2 += residual * residual / variance
    return beta, chi2


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(rhs)
    aug = [row[:] + [rhs[index]] for index, row in enumerate(matrix)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(aug[row][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        if abs(scale) < 1e-15:
            raise ValueError("owner columns are singular")
        for row in range(col, size + 1):
            aug[col][row] /= scale
        for other in range(size):
            if other == col:
                continue
            factor = aug[other][col]
            for row in range(col, size + 1):
                aug[other][row] -= factor * aug[col][row]
    return [aug[index][size] for index in range(size)]


def subset_fits(measurement: list[float], nominal: dict, planes, variance: float) -> list[dict]:
    packed = nominal_columns(nominal, planes)
    names = [name for name in nominal if name != F6]
    owner_sets = []
    for size in (1, 2):
        owner_sets.extend(_combinations(names, size))
    owner_sets.append((F6,))
    for owners in list(owner_sets):
        if F6 not in owners and len(owners) <= 2:
            owner_sets.append(tuple(list(owners) + [F6]))
    seen = set()
    fits = []
    for owners in owner_sets:
        key = tuple(sorted(owners))
        if key in seen or len([name for name in owners if name != F6]) > 2:
            continue
        seen.add(key)
        columns = []
        labels = []
        for name in owners:
            for column in packed[name]:
                columns.append(column)
                labels.append(name)
        try:
            beta, chi2 = fit_columns(measurement, columns, variance)
        except ValueError:
            continue
        by_owner = {name: [] for name in owners}
        for label, value in zip(labels, beta):
            by_owner[label].append(value)
        fits.append({"owners": key, "chi2": chi2, "beta": by_owner})
    fits.sort(key=lambda item: (item["chi2"], item["owners"]))
    return fits


def _combinations(names: list[str], size: int) -> list[tuple[str, ...]]:
    if size == 1:
        return [(name,) for name in names]
    found = []
    for index, name in enumerate(names):
        for rest in _combinations(names[index + 1:], size - 1):
            found.append((name, *rest))
    return found
