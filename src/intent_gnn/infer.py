import argparse
import json
from pathlib import Path

import torch

from .config import GraphConfig, ModelConfig, PostProcessConfig
from .dataset import _parse_sequence
from .graph_builder import IntentGraphBuilder
from .model import IntentGNN
from .postprocess import ObjectPrediction, compute_preemptive_alert, suppress_reattendance
from .train import move_batch_to_device


def load_checkpoint_bundle(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    graph_cfg_raw = checkpoint.get("graph_cfg", {})
    if isinstance(graph_cfg_raw, GraphConfig):
        graph_cfg = graph_cfg_raw
    else:
        graph_cfg = GraphConfig(**graph_cfg_raw) if graph_cfg_raw else GraphConfig()

    model_cfg_raw = checkpoint.get("model_cfg", {})
    if isinstance(model_cfg_raw, ModelConfig):
        model_cfg = model_cfg_raw
    else:
        model_cfg = ModelConfig(**model_cfg_raw) if model_cfg_raw else ModelConfig(hidden_dim=graph_cfg.hidden_dim)
    return checkpoint, graph_cfg, model_cfg


def predict_sequence_file(sequence_path: str, checkpoint_path: str):
    checkpoint, graph_cfg, model_cfg = load_checkpoint_bundle(checkpoint_path)
    builder = IntentGraphBuilder(graph_cfg)
    sequence = _parse_sequence(Path(sequence_path))
    samples = builder.build_samples(sequence)
    if not samples:
        raise ValueError("Sequence is too short for the configured temporal window.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntentGNN(
        person_dim=graph_cfg.person_feature_dim,
        object_dim=graph_cfg.object_feature_dim,
        zone_dim=graph_cfg.zone_feature_dim,
        edge_dim=graph_cfg.edge_feature_dim,
        config=model_cfg,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    batch = move_batch_to_device(samples[-1], device)
    with torch.no_grad():
        outputs = model(batch)

    unattended_probs = torch.sigmoid(outputs["unattended_logits"]).cpu().tolist()
    risk_scores = torch.sigmoid(outputs["risk_logits"]).cpu().tolist()
    owner_probs = torch.sigmoid(outputs["owner_logits"]).cpu().tolist()

    owner_candidates = {track_id: [] for track_id in batch.object_track_ids}
    object_node_indices = batch.object_node_indices.cpu().tolist()
    for idx, pair in enumerate(batch.owner_pair_indices.cpu().tolist()):
        person_node_idx, object_node_idx = pair
        object_local_idx = object_node_indices.index(object_node_idx)
        object_track_id = batch.object_track_ids[object_local_idx]
        person_track_id = batch.person_track_ids[person_node_idx]
        owner_candidates[object_track_id].append({"person_track_id": person_track_id, "score": float(owner_probs[idx])})

    preds = []
    pp_cfg = PostProcessConfig()
    for idx, object_track_id in enumerate(batch.object_track_ids):
        pred = ObjectPrediction(
            object_track_id=object_track_id,
            unattended_probability=float(unattended_probs[idx]),
            risk_score=float(risk_scores[idx]),
            owner_candidates=sorted(owner_candidates[object_track_id], key=lambda item: item["score"], reverse=True),
        )
        pred.preemptive_alert = compute_preemptive_alert([pred.risk_score], pp_cfg)
        preds.append(pred)

    preds = suppress_reattendance(preds, recent_owner_distances={}, config=pp_cfg)
    return [
        {
            "object_track_id": pred.object_track_id,
            "unattended_probability": round(pred.unattended_probability, 4),
            "risk_score": round(pred.risk_score, 4),
            "suppressed_by_reattendance": pred.suppressed_by_reattendance,
            "preemptive_alert": pred.preemptive_alert,
            "owner_candidates": pred.owner_candidates[:3],
        }
        for pred in preds
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    predictions = predict_sequence_file(args.sequence, args.checkpoint)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(predictions, indent=2), encoding="utf-8")

    for pred in predictions:
        print(pred)


if __name__ == "__main__":
    main()
