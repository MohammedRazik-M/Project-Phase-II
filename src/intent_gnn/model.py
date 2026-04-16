from typing import Dict

import torch
from torch import nn

from .config import ModelConfig
from .graph_builder import NODE_OBJECT, NODE_PERSON, NODE_ZONE
from .schemas import GraphBatch


class EdgeAwareMessagePassing(nn.Module):
    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(x)

        src, dst = edge_index[0], edge_index[1]
        messages = self.message_mlp(torch.cat([x[src], x[dst], edge_features], dim=-1))
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, messages)
        updated = self.update_mlp(torch.cat([x, agg], dim=-1))
        return self.norm(x + updated)


class IntentGNN(nn.Module):
    def __init__(self, person_dim: int, object_dim: int, zone_dim: int, edge_dim: int, config: ModelConfig):
        super().__init__()
        self.config = config

        self.person_proj = nn.Linear(person_dim, config.hidden_dim)
        self.object_proj = nn.Linear(person_dim, config.hidden_dim)
        self.zone_proj = nn.Linear(person_dim, config.hidden_dim)
        self.type_embed = nn.Embedding(3, config.hidden_dim)

        self.layers = nn.ModuleList(
            [EdgeAwareMessagePassing(config.hidden_dim, edge_dim, config.dropout) for _ in range(config.num_layers)]
        )

        self.object_classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.owner_head = nn.Sequential(
            nn.Linear(config.hidden_dim * 2 + edge_dim + 1, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )
        self.risk_head = nn.Sequential(
            nn.Linear(config.hidden_dim + 1, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def encode_nodes(self, batch: GraphBatch) -> torch.Tensor:
        x = batch.node_features
        node_types = batch.node_types
        hidden = torch.zeros(x.size(0), self.config.hidden_dim, device=x.device, dtype=x.dtype)

        person_mask = node_types == NODE_PERSON
        object_mask = node_types == NODE_OBJECT
        zone_mask = node_types == NODE_ZONE

        if person_mask.any():
            hidden[person_mask] = self.person_proj(x[person_mask])
        if object_mask.any():
            hidden[object_mask] = self.object_proj(x[object_mask])
        if zone_mask.any():
            hidden[zone_mask] = self.zone_proj(x[zone_mask])

        hidden = hidden + self.type_embed(node_types)
        for layer in self.layers:
            hidden = layer(hidden, batch.edge_index, batch.edge_features)
        return hidden

    def forward(self, batch: GraphBatch) -> Dict[str, torch.Tensor]:
        node_embeddings = self.encode_nodes(batch)

        if batch.object_node_indices.numel() > 0:
            object_embeddings = node_embeddings[batch.object_node_indices]
            unattended_logits = self.object_classifier(object_embeddings).squeeze(-1)
            risk_logits = self.risk_head(torch.cat([object_embeddings, batch.risk_zone_features], dim=-1)).squeeze(-1)
        else:
            object_embeddings = node_embeddings.new_zeros((0, self.config.hidden_dim))
            unattended_logits = node_embeddings.new_zeros((0,))
            risk_logits = node_embeddings.new_zeros((0,))

        if batch.owner_pair_indices.numel() > 0:
            person_emb = node_embeddings[batch.owner_pair_indices[:, 0]]
            object_emb = node_embeddings[batch.owner_pair_indices[:, 1]]
            owner_logits = self.owner_head(
                torch.cat([person_emb, object_emb, batch.owner_pair_edge_features], dim=-1)
            ).squeeze(-1)
        else:
            owner_logits = torch.zeros(0, device=node_embeddings.device)

        return {
            "node_embeddings": node_embeddings,
            "unattended_logits": unattended_logits,
            "owner_logits": owner_logits,
            "risk_logits": risk_logits,
        }
