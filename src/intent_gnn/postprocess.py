from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .config import PostProcessConfig


@dataclass
class ObjectPrediction:
    object_track_id: int
    unattended_probability: float
    risk_score: float
    owner_candidates: List[Dict[str, float]]
    suppressed_by_reattendance: bool = False
    preemptive_alert: bool = False


def suppress_reattendance(
    predictions: List[ObjectPrediction],
    recent_owner_distances: Dict[int, float],
    config: PostProcessConfig,
) -> List[ObjectPrediction]:
    for pred in predictions:
        if pred.object_track_id in recent_owner_distances:
            if recent_owner_distances[pred.object_track_id] <= config.reattendance_distance:
                pred.suppressed_by_reattendance = True
    return predictions


def compute_preemptive_alert(separation_history: List[float], config: PostProcessConfig) -> bool:
    if not separation_history:
        return False
    recent = separation_history[-config.preemptive_window_frames :]
    if len(recent) < 3:
        return False
    x = np.arange(len(recent), dtype=np.float32)
    y = np.asarray(recent, dtype=np.float32)
    slope = float(np.polyfit(x, y, 1)[0]) if len(recent) >= 2 else 0.0
    trend_score = 1.0 / (1.0 + np.exp(-8.0 * slope))
    return trend_score >= config.preemptive_threshold
