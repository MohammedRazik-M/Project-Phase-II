from dataclasses import dataclass


@dataclass
class GraphConfig:
    temporal_window: int = 8
    max_person_object_distance: float = 0.25
    max_person_person_distance: float = 0.18
    zone_distance_scale: float = 0.35
    appearance_dim: int = 4
    hidden_dim: int = 128
    person_feature_dim: int = 17
    object_feature_dim: int = 13
    zone_feature_dim: int = 6
    edge_feature_dim: int = 11


@dataclass
class ModelConfig:
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1


@dataclass
class PostProcessConfig:
    unattended_threshold: float = 0.5
    owner_threshold: float = 0.5
    risk_threshold: float = 0.6
    reattendance_window_frames: int = 40
    reattendance_distance: float = 0.12
    preemptive_window_frames: int = 20
    preemptive_threshold: float = 0.65


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    unattended_loss_weight: float = 1.0
    owner_loss_weight: float = 1.0
    risk_loss_weight: float = 0.5
