from typing import Iterable, Sequence

import numpy as np

from .schemas import Detection, Zone


def normalize_bbox(bbox: Sequence[float], frame_width: float = 1.0, frame_height: float = 1.0) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.asarray([x1 / frame_width, y1 / frame_height, x2 / frame_width, y2 / frame_height], dtype=np.float32)


def center_distance(a: Detection, b: Detection, frame_width: float = 1.0, frame_height: float = 1.0) -> float:
    ax, ay = a.center
    bx, by = b.center
    dx = (ax - bx) / frame_width
    dy = (ay - by) / frame_height
    return float(np.sqrt(dx * dx + dy * dy))


def velocity(history: Sequence[Detection], frame_width: float = 1.0, frame_height: float = 1.0) -> np.ndarray:
    if len(history) < 2:
        return np.zeros(2, dtype=np.float32)
    c0 = np.asarray(history[-2].center, dtype=np.float32)
    c1 = np.asarray(history[-1].center, dtype=np.float32)
    delta = c1 - c0
    delta[0] /= frame_width
    delta[1] /= frame_height
    return delta.astype(np.float32)


def dwell_time(history: Sequence[Detection]) -> float:
    return float(len(history))


def zone_distance(det: Detection, zone: Zone) -> float:
    cx, cy = det.center
    zx, zy = zone.centroid
    dx = cx - zx
    dy = cy - zy
    return float(np.sqrt(dx * dx + dy * dy))


def separation_trend(person_hist: Sequence[Detection], object_hist: Sequence[Detection], frame_width: float = 1.0, frame_height: float = 1.0) -> float:
    if len(person_hist) < 2 or len(object_hist) < 2:
        return 0.0
    d_prev = center_distance(person_hist[-2], object_hist[-2], frame_width, frame_height)
    d_now = center_distance(person_hist[-1], object_hist[-1], frame_width, frame_height)
    return float(d_now - d_prev)


def motion_alignment(person_hist: Sequence[Detection], object_hist: Sequence[Detection], frame_width: float = 1.0, frame_height: float = 1.0) -> float:
    pv = velocity(person_hist, frame_width, frame_height)
    ov = velocity(object_hist, frame_width, frame_height)
    denom = (np.linalg.norm(pv) * np.linalg.norm(ov)) + 1e-6
    if denom == 0:
        return 0.0
    return float(np.dot(pv, ov) / denom)


def intent_feature_vector(person_hist: Sequence[Detection], object_hist: Sequence[Detection], zones: Iterable[Zone]) -> np.ndarray:
    person_now = person_hist[-1]
    object_now = object_hist[-1]
    prox = center_distance(person_now, object_now)
    sep = separation_trend(person_hist, object_hist)
    align = motion_alignment(person_hist, object_hist)
    person_speed = float(np.linalg.norm(velocity(person_hist)))
    object_speed = float(np.linalg.norm(velocity(object_hist)))
    zone_dists = [zone_distance(object_now, zone) for zone in zones]
    nearest_zone = min(zone_dists) if zone_dists else 0.0
    return np.asarray(
        [
            prox,
            sep,
            align,
            person_speed,
            object_speed,
            dwell_time(object_hist),
            dwell_time(person_hist),
            nearest_zone,
        ],
        dtype=np.float32,
    )


def heuristic_intent_score(feature_vec: np.ndarray) -> float:
    prox, sep, align, person_speed, _, object_dwell, _, nearest_zone = feature_vec.tolist()
    score = (
        0.35 * min(sep * 4.0, 1.0)
        + 0.25 * min(person_speed * 5.0, 1.0)
        + 0.20 * (1.0 - max(min(align * 0.5 + 0.5, 1.0), 0.0))
        + 0.10 * min(object_dwell / 30.0, 1.0)
        + 0.10 * min(nearest_zone, 1.0)
        - 0.20 * (1.0 - min(prox * 4.0, 1.0))
    )
    return float(np.clip(score, 0.0, 1.0))
