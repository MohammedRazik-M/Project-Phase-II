import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


PERSON_CLASS_IDS = {0}
OBJECT_CLASS_IDS = {24, 26, 28}
OBJECT_CLASS_NAMES = {24: "backpack", 26: "handbag", 28: "suitcase"}


def _lazy_import_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for video ingestion. Install it with `python -m pip install opencv-python-headless`."
        ) from exc
    return cv2


def _lazy_import_ultralytics():
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        return None
    return YOLO


@dataclass
class Track:
    track_id: int
    bbox: Tuple[float, float, float, float]
    class_name: str
    confidence: float
    missed: int = 0

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


class CentroidTracker:
    def __init__(self, max_distance: float = 0.08, max_missed: int = 12):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.next_track_id = 1
        self.tracks: List[Track] = []

    def update(self, detections: Sequence[Dict[str, object]]) -> List[Track]:
        unmatched_tracks = set(range(len(self.tracks)))
        assigned = {}

        for det_idx, det in enumerate(detections):
            best_idx = None
            best_dist = float("inf")
            dcx, dcy = _bbox_center(det["bbox"])
            for track_idx in list(unmatched_tracks):
                track = self.tracks[track_idx]
                if track.class_name != det["class_name"]:
                    continue
                tcx, tcy = track.center
                dist = ((dcx - tcx) ** 2 + (dcy - tcy) ** 2) ** 0.5
                if dist < best_dist and dist <= self.max_distance:
                    best_dist = dist
                    best_idx = track_idx
            if best_idx is not None:
                assigned[det_idx] = best_idx
                unmatched_tracks.remove(best_idx)

        for det_idx, track_idx in assigned.items():
            det = detections[det_idx]
            track = self.tracks[track_idx]
            track.bbox = tuple(det["bbox"])  # type: ignore[arg-type]
            track.confidence = float(det["confidence"])
            track.missed = 0

        for track_idx in list(unmatched_tracks):
            self.tracks[track_idx].missed += 1

        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]

        matched_dets = set(assigned.keys())
        for det_idx, det in enumerate(detections):
            if det_idx in matched_dets:
                continue
            self.tracks.append(
                Track(
                    track_id=self.next_track_id,
                    bbox=tuple(det["bbox"]),  # type: ignore[arg-type]
                    class_name=str(det["class_name"]),
                    confidence=float(det["confidence"]),
                )
            )
            self.next_track_id += 1

        return list(self.tracks)


def _bbox_center(bbox: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def load_zones(path: Optional[str]) -> List[Dict[str, object]]:
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "zones" in data:
        return data["zones"]
    if isinstance(data, list):
        return data
    raise ValueError("Zone config must be a JSON list or a JSON object containing a `zones` key.")


class VideoSequenceBuilder:
    def __init__(
        self,
        detector: str = "auto",
        yolo_model_name: str = "yolov8n.pt",
        frame_stride: int = 3,
        tracker_max_distance: float = 0.08,
        tracker_max_missed: int = 12,
    ):
        self.detector = detector
        self.yolo_model_name = yolo_model_name
        self.frame_stride = frame_stride
        self.person_tracker = CentroidTracker(max_distance=tracker_max_distance, max_missed=tracker_max_missed)
        self.object_tracker = CentroidTracker(max_distance=tracker_max_distance, max_missed=tracker_max_missed)

    def build_sequence(self, video_path: str, output_json: str, zones_path: Optional[str] = None) -> Dict[str, object]:
        cv2 = _lazy_import_cv2()
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        fps = float(video.get(cv2.CAP_PROP_FPS) or 10.0)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = float(video.get(cv2.CAP_PROP_FRAME_WIDTH) or 1.0)
        height = float(video.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1.0)

        yolo = None
        if self.detector in {"auto", "yolo"}:
            YOLO = _lazy_import_ultralytics()
            if YOLO is not None:
                yolo = YOLO(self.yolo_model_name)
            elif self.detector == "yolo":
                raise RuntimeError(
                    "Ultralytics is not installed. Install it with `python -m pip install ultralytics` or use `--detector motion`."
                )

        backsub = None
        if yolo is None:
            backsub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)

        frames: List[Dict[str, object]] = []
        frame_index = 0
        processed_index = 0
        zones = load_zones(zones_path)

        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame_index % self.frame_stride != 0:
                frame_index += 1
                continue

            detections = self._detect_frame(frame, width, height, yolo, backsub)
            people = [det for det in detections if det["class_name"] == "person"]
            objects = [det for det in detections if det["class_name"] != "person"]

            tracked_people = self.person_tracker.update(people)
            tracked_objects = self.object_tracker.update(objects)

            frames.append(
                {
                    "frame_index": processed_index,
                    "people": [self._track_to_json(track) for track in tracked_people],
                    "objects": [self._track_to_json(track) for track in tracked_objects],
                    "labels": {
                        "unattended_object_ids": [],
                        "owner_pairs": [],
                        "risk_scores": {},
                    },
                }
            )

            frame_index += 1
            processed_index += 1

        video.release()

        sequence = {
            "camera_id": Path(video_path).stem,
            "fps": fps / max(self.frame_stride, 1),
            "source_video": str(Path(video_path)),
            "frame_size": {"width": width, "height": height},
            "zones": zones,
            "frames": frames,
            "metadata": {
                "detector": "yolo" if yolo is not None else "motion",
                "yolo_model_name": self.yolo_model_name if yolo is not None else None,
                "frame_stride": self.frame_stride,
                "original_frame_count": total_frames,
            },
        }
        Path(output_json).write_text(json.dumps(sequence, indent=2), encoding="utf-8")
        return sequence

    def _detect_frame(self, frame, width: float, height: float, yolo, backsub) -> List[Dict[str, object]]:
        if yolo is not None:
            return self._detect_with_yolo(frame, width, height, yolo)
        return self._detect_with_motion(frame, width, height, backsub)

    def _detect_with_yolo(self, frame, width: float, height: float, yolo) -> List[Dict[str, object]]:
        result = yolo.predict(frame, verbose=False)[0]
        detections: List[Dict[str, object]] = []
        if result.boxes is None:
            return detections
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            bbox = (
                max(0.0, min(1.0, x1 / width)),
                max(0.0, min(1.0, y1 / height)),
                max(0.0, min(1.0, x2 / width)),
                max(0.0, min(1.0, y2 / height)),
            )
            if cls_id in PERSON_CLASS_IDS:
                detections.append({"bbox": bbox, "confidence": conf, "class_name": "person"})
            elif cls_id in OBJECT_CLASS_IDS:
                detections.append(
                    {
                        "bbox": bbox,
                        "confidence": conf,
                        "class_name": OBJECT_CLASS_NAMES.get(cls_id, "object"),
                    }
                )
        return detections

    def _detect_with_motion(self, frame, width: float, height: float, backsub) -> List[Dict[str, object]]:
        cv2 = _lazy_import_cv2()
        fgmask = backsub.apply(frame)
        kernel = np.ones((5, 5), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
        fgmask = cv2.dilate(fgmask, kernel, iterations=2)
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: List[Dict[str, object]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 800:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            aspect = h / max(w, 1)
            class_name = "person" if aspect > 1.2 else "object"
            detections.append(
                {
                    "bbox": (
                        max(0.0, min(1.0, x / width)),
                        max(0.0, min(1.0, y / height)),
                        max(0.0, min(1.0, (x + w) / width)),
                        max(0.0, min(1.0, (y + h) / height)),
                    ),
                    "confidence": 0.5,
                    "class_name": class_name,
                }
            )
        return detections

    def _track_to_json(self, track: Track) -> Dict[str, object]:
        item = {
            "track_id": track.track_id,
            "bbox": [round(v, 6) for v in track.bbox],
            "confidence": round(track.confidence, 4),
        }
        if track.class_name == "person":
            item["embedding"] = [0.0, 0.0, 0.0, 0.0]
        else:
            item["class_name"] = track.class_name
        return item
