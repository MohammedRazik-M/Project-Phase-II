from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch

from .config import GraphConfig
from .features import center_distance, heuristic_intent_score, intent_feature_vector, normalize_bbox, velocity, zone_distance
from .schemas import Detection, FrameRecord, GraphBatch, OwnerPairLabel, SequenceRecord, Zone


NODE_PERSON = 0
NODE_OBJECT = 1
NODE_ZONE = 2


class IntentGraphBuilder:
    def __init__(self, config: GraphConfig):
        self.config = config

    def build_samples(self, sequence: SequenceRecord) -> List[GraphBatch]:
        samples: List[GraphBatch] = []
        for idx in range(self.config.temporal_window - 1, len(sequence.frames)):
            window = sequence.frames[idx - self.config.temporal_window + 1 : idx + 1]
            samples.append(self.build_graph(window, sequence.zones, sequence.camera_id))
        return samples

    def build_graph(self, window: List[FrameRecord], zones: List[Zone], camera_id: str) -> GraphBatch:
        current = window[-1]
        person_history = self._collect_history(window, kind="people")
        object_history = self._collect_history(window, kind="objects")

        node_features: List[np.ndarray] = []
        node_types: List[int] = []
        person_node_map: Dict[int, int] = {}
        object_node_map: Dict[int, int] = {}
        zone_node_map: Dict[str, int] = {}

        for det in current.people:
            person_node_map[det.track_id] = len(node_features)
            node_features.append(self._person_features(det, person_history[det.track_id]))
            node_types.append(NODE_PERSON)

        for det in current.objects:
            object_node_map[det.track_id] = len(node_features)
            node_features.append(self._object_features(det, object_history[det.track_id]))
            node_types.append(NODE_OBJECT)

        for zone in zones:
            zone_node_map[zone.zone_id] = len(node_features)
            node_features.append(self._zone_features(zone))
            node_types.append(NODE_ZONE)

        edge_pairs: List[Tuple[int, int]] = []
        edge_features: List[np.ndarray] = []
        owner_pairs: List[Tuple[int, int]] = []
        owner_pair_edge_features: List[np.ndarray] = []

        for person in current.people:
            for obj in current.objects:
                dist = center_distance(person, obj)
                if dist <= self.config.max_person_object_distance:
                    p_hist = person_history[person.track_id]
                    o_hist = object_history[obj.track_id]
                    intent_vec = intent_feature_vector(p_hist, o_hist, zones)
                    intent_score = heuristic_intent_score(intent_vec)
                    feat = np.concatenate(
                        [
                            intent_vec,
                            np.asarray([dist, float(person.confidence), float(obj.confidence)], dtype=np.float32),
                        ]
                    ).astype(np.float32)
                    edge_pairs.extend(
                        [
                            (person_node_map[person.track_id], object_node_map[obj.track_id]),
                            (object_node_map[obj.track_id], person_node_map[person.track_id]),
                        ]
                    )
                    edge_features.extend([feat, feat])
                    owner_pairs.append((person_node_map[person.track_id], object_node_map[obj.track_id]))
                    owner_pair_edge_features.append(np.concatenate([feat, np.asarray([intent_score], dtype=np.float32)], axis=0))

        people = current.people
        for idx_a, person_a in enumerate(people):
            for person_b in people[idx_a + 1 :]:
                dist = center_distance(person_a, person_b)
                if dist <= self.config.max_person_person_distance:
                    feat = self._edge_feature(dist, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    edge_pairs.extend(
                        [
                            (person_node_map[person_a.track_id], person_node_map[person_b.track_id]),
                            (person_node_map[person_b.track_id], person_node_map[person_a.track_id]),
                        ]
                    )
                    edge_features.extend([feat, feat])

        for obj in current.objects:
            for zone in zones:
                dist = zone_distance(obj, zone)
                feat = self._edge_feature(dist, 0.0, 0.0, 0.0, 0.0, 0.0, zone.risk_bias, 1.0 if zone.zone_type == "exit" else 0.0, 0.0, 0.0, 0.0)
                edge_pairs.append((object_node_map[obj.track_id], zone_node_map[zone.zone_id]))
                edge_features.append(feat)

        for person in current.people:
            for zone in zones:
                dist = zone_distance(person, zone)
                feat = self._edge_feature(dist, 0.0, 0.0, 0.0, 0.0, 0.0, zone.risk_bias, 0.0, 1.0 if zone.zone_type == "waiting" else 0.0, 0.0, 0.0)
                edge_pairs.append((person_node_map[person.track_id], zone_node_map[zone.zone_id]))
                edge_features.append(feat)

        object_targets = self._build_unattended_targets(current)
        owner_targets = self._build_owner_targets(current.labels.owner_pairs, current.people, current.objects)
        risk_targets, risk_zone_features = self._build_risk_targets(current, zones)

        return GraphBatch(
            node_features=torch.tensor(np.asarray(node_features), dtype=torch.float32),
            node_types=torch.tensor(node_types, dtype=torch.long),
            edge_index=torch.tensor(np.asarray(edge_pairs).T if edge_pairs else np.zeros((2, 0), dtype=np.int64), dtype=torch.long),
            edge_features=torch.tensor(np.asarray(edge_features) if edge_features else np.zeros((0, self.config.edge_feature_dim), dtype=np.float32), dtype=torch.float32),
            object_node_indices=torch.tensor([object_node_map[obj.track_id] for obj in current.objects], dtype=torch.long),
            owner_pair_indices=torch.tensor(np.asarray(owner_pairs) if owner_pairs else np.zeros((0, 2), dtype=np.int64), dtype=torch.long),
            owner_pair_edge_features=torch.tensor(np.asarray(owner_pair_edge_features) if owner_pair_edge_features else np.zeros((0, self.config.edge_feature_dim + 1), dtype=np.float32), dtype=torch.float32),
            risk_zone_features=torch.tensor(np.asarray(risk_zone_features), dtype=torch.float32),
            unattended_targets=torch.tensor(object_targets, dtype=torch.float32),
            owner_targets=torch.tensor(owner_targets, dtype=torch.float32),
            risk_targets=torch.tensor(risk_targets, dtype=torch.float32),
            object_track_ids=[obj.track_id for obj in current.objects],
            person_track_ids=[person.track_id for person in current.people],
            metadata={"camera_id": camera_id, "frame_index": current.frame_index},
        )

    def _collect_history(self, window: List[FrameRecord], kind: str) -> Dict[int, List[Detection]]:
        history: Dict[int, List[Detection]] = defaultdict(list)
        for frame in window:
            detections = frame.people if kind == "people" else frame.objects
            for det in detections:
                history[det.track_id].append(det)
        return history

    def _edge_feature(self, *values: float) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        if arr.shape[0] != self.config.edge_feature_dim:
            raise ValueError(f"Expected {self.config.edge_feature_dim} edge features but got {arr.shape[0]}")
        return arr

    def _pad_embedding(self, det: Detection) -> np.ndarray:
        base = np.zeros(self.config.appearance_dim, dtype=np.float32)
        if det.embedding:
            emb = np.asarray(det.embedding[: self.config.appearance_dim], dtype=np.float32)
            base[: len(emb)] = emb
        return base

    def _pad_node_feature(self, features: np.ndarray) -> np.ndarray:
        target_dim = self.config.person_feature_dim
        if features.shape[0] > target_dim:
            raise ValueError(f"Node feature length {features.shape[0]} exceeds configured width {target_dim}")
        if features.shape[0] == target_dim:
            return features.astype(np.float32)
        padded = np.zeros(target_dim, dtype=np.float32)
        padded[: features.shape[0]] = features
        return padded

    def _person_features(self, det: Detection, history: List[Detection]) -> np.ndarray:
        bbox = normalize_bbox(det.bbox)
        vel = velocity(history)
        cx, cy = det.center
        size = det.size
        features = np.concatenate(
            [
                bbox,
                np.asarray([cx, cy, size[0], size[1], det.area, det.confidence], dtype=np.float32),
                vel,
                np.asarray([float(len(history))], dtype=np.float32),
                self._pad_embedding(det),
            ]
        )
        return self._pad_node_feature(features.astype(np.float32))

    def _object_features(self, det: Detection, history: List[Detection]) -> np.ndarray:
        bbox = normalize_bbox(det.bbox)
        vel = velocity(history)
        cx, cy = det.center
        size = det.size
        features = np.concatenate(
            [
                bbox,
                np.asarray([cx, cy, size[0], size[1], det.area, det.confidence], dtype=np.float32),
                vel,
                np.asarray([float(len(history))], dtype=np.float32),
            ]
        )
        return self._pad_node_feature(features.astype(np.float32))

    def _zone_features(self, zone: Zone) -> np.ndarray:
        cx, cy = zone.centroid
        one_hot = np.asarray(
            [
                1.0 if zone.zone_type == "exit" else 0.0,
                1.0 if zone.zone_type == "waiting" else 0.0,
                1.0 if zone.zone_type == "restricted" else 0.0,
            ],
            dtype=np.float32,
        )
        features = np.concatenate([np.asarray([cx, cy, zone.risk_bias], dtype=np.float32), one_hot]).astype(np.float32)
        return self._pad_node_feature(features)

    def _build_unattended_targets(self, current: FrameRecord) -> np.ndarray:
        labels = set(current.labels.unattended_object_ids)
        return np.asarray([1.0 if obj.track_id in labels else 0.0 for obj in current.objects], dtype=np.float32)

    def _build_owner_targets(self, labels: List[OwnerPairLabel], people: List[Detection], objects: List[Detection]) -> np.ndarray:
        positives = {(label.person_track_id, label.object_track_id) for label in labels}
        targets: List[float] = []
        for person in people:
            for obj in objects:
                if center_distance(person, obj) <= self.config.max_person_object_distance:
                    targets.append(1.0 if (person.track_id, obj.track_id) in positives else 0.0)
        return np.asarray(targets, dtype=np.float32)

    def _build_risk_targets(self, current: FrameRecord, zones: List[Zone]):
        risk_targets: List[float] = []
        zone_features: List[np.ndarray] = []
        max_zone_bias = max((zone.risk_bias for zone in zones), default=0.0)
        for obj in current.objects:
            risk_targets.append(float(current.labels.risk_scores.get(str(obj.track_id), 0.0)))
            zone_features.append(np.asarray([max_zone_bias], dtype=np.float32))
        return np.asarray(risk_targets, dtype=np.float32), zone_features
