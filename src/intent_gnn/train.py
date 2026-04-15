import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from .config import GraphConfig, ModelConfig, TrainingConfig
from .dataset import IntentGraphDataset, identity_collate
from .model import IntentGNN


def compute_loss(outputs, batch, cfg: TrainingConfig):
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    unattended_loss = bce(outputs["unattended_logits"], batch.unattended_targets)
    owner_loss = (
        bce(outputs["owner_logits"], batch.owner_targets)
        if outputs["owner_logits"].numel() > 0 and batch.owner_targets.numel() > 0
        else torch.zeros((), device=batch.node_features.device)
    )
    risk_loss = mse(torch.sigmoid(outputs["risk_logits"]), batch.risk_targets)

    total = (
        cfg.unattended_loss_weight * unattended_loss
        + cfg.owner_loss_weight * owner_loss
        + cfg.risk_loss_weight * risk_loss
    )
    return total, {
        "unattended": unattended_loss.detach().item(),
        "owner": owner_loss.detach().item() if owner_loss.numel() > 0 else 0.0,
        "risk": risk_loss.detach().item(),
    }


def run_epoch(model, loader, optimizer, cfg, device, train: bool):
    model.train(mode=train)
    totals = {"loss": 0.0, "unattended": 0.0, "owner": 0.0, "risk": 0.0, "steps": 0}

    for items in tqdm(loader, disable=False):
        for batch in items:
            batch = move_batch_to_device(batch, device)
            with torch.set_grad_enabled(train):
                outputs = model(batch)
                loss, parts = compute_loss(outputs, batch, cfg)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            totals["loss"] += loss.detach().item()
            totals["unattended"] += parts["unattended"]
            totals["owner"] += parts["owner"]
            totals["risk"] += parts["risk"]
            totals["steps"] += 1

    steps = max(totals["steps"], 1)
    return {k: v / steps for k, v in totals.items() if k != "steps"}


def move_batch_to_device(batch, device):
    batch.node_features = batch.node_features.to(device)
    batch.node_types = batch.node_types.to(device)
    batch.edge_index = batch.edge_index.to(device)
    batch.edge_features = batch.edge_features.to(device)
    batch.object_node_indices = batch.object_node_indices.to(device)
    batch.owner_pair_indices = batch.owner_pair_indices.to(device)
    batch.owner_pair_edge_features = batch.owner_pair_edge_features.to(device)
    batch.risk_zone_features = batch.risk_zone_features.to(device)
    batch.unattended_targets = batch.unattended_targets.to(device)
    batch.owner_targets = batch.owner_targets.to(device)
    batch.risk_targets = batch.risk_targets.to(device)
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--checkpoint", default="intent_gnn.pt")
    args = parser.parse_args()

    graph_cfg = GraphConfig()
    train_cfg = TrainingConfig(epochs=args.epochs)
    model_cfg = ModelConfig(hidden_dim=graph_cfg.hidden_dim)

    dataset = IntentGraphDataset(args.data_dir, graph_cfg)
    if len(dataset) == 0:
        raise ValueError("No training samples found. Add JSON sequence files first.")

    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=identity_collate)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=identity_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntentGNN(
        person_dim=graph_cfg.person_feature_dim,
        object_dim=graph_cfg.object_feature_dim,
        zone_dim=graph_cfg.zone_feature_dim,
        edge_dim=graph_cfg.edge_feature_dim,
        config=model_cfg,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)

    best_val = float("inf")
    checkpoint_path = Path(args.checkpoint)
    for epoch in range(train_cfg.epochs):
        train_metrics = run_epoch(model, train_loader, optimizer, train_cfg, device, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, train_cfg, device, train=False)
        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_unattended={val_metrics['unattended']:.4f} "
            f"val_owner={val_metrics['owner']:.4f} "
            f"val_risk={val_metrics['risk']:.4f}"
        )
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "graph_cfg": asdict(graph_cfg),
                    "model_cfg": asdict(model_cfg),
                },
                checkpoint_path,
            )


if __name__ == "__main__":
    main()
