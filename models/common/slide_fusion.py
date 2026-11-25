"""Fusion alternatives for one embedding per available modality."""
from itertools import combinations

import torch
from torch import nn


FUSION_TYPES = ("cmaa", "concat", "gated", "low_rank", "bottleneck", "modality_moe")


class ConcatFusion(nn.Module):
    def __init__(self, dim, n_modalities, dropout):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_modalities * (dim + 1), dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, tokens, mask):
        return self.mlp(torch.cat([tokens.flatten(1), mask.to(tokens.dtype)], dim=1))


class GatedResidualFusion(nn.Module):
    def __init__(self, dim, n_modalities, primary, dropout):
        super().__init__()
        self.primary = primary
        self.secondary = [i for i in range(n_modalities) if i != primary]
        self.gates = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in self.secondary)
        self.dropout = nn.Dropout(dropout)
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.0)

    def forward(self, tokens, mask):
        primary = tokens[:, self.primary]
        fallback = tokens.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        updates = [
            torch.sigmoid(gate(torch.cat([primary, tokens[:, i]], dim=-1))) * tokens[:, i]
            for i, gate in zip(self.secondary, self.gates)
        ]
        fused = primary + self.dropout(torch.stack(updates, dim=1).sum(dim=1))
        return torch.where(mask[:, self.primary:self.primary + 1], fused, fallback)


class LowRankFusion(nn.Module):
    def __init__(self, dim, n_modalities, dropout, rank=128):
        super().__init__()
        self.pairs = list(combinations(range(n_modalities), 2))
        self.factors = nn.ModuleList(nn.Linear(dim, rank, bias=False) for _ in range(n_modalities))
        self.project = nn.Linear(rank * len(self.pairs), dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, mask):
        factors = [layer(tokens[:, i]) for i, layer in enumerate(self.factors)]
        products = torch.cat([factors[i] * factors[j] for i, j in self.pairs], dim=-1)
        main_effect = tokens.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return main_effect + self.dropout(self.project(products))


class BottleneckFusion(nn.Module):
    def __init__(self, dim, n_modalities, heads, dropout):
        super().__init__()
        self.latents = nn.Parameter(torch.empty(1, 2, dim))
        self.modality_embedding = nn.Parameter(torch.empty(1, n_modalities, dim))
        nn.init.normal_(self.latents, std=0.02)
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(2 * dim, dim)

    def forward(self, tokens, mask):
        latents = self.latents.expand(tokens.size(0), -1, -1)
        context = tokens + self.modality_embedding.to(tokens.dtype)
        attended, _ = self.attn(latents, context, context, key_padding_mask=~mask, need_weights=False)
        return self.output(self.norm(latents + attended).flatten(1))


class ModalityExpertFusion(nn.Module):
    """Feature-level adaptation of SimMLM's dynamic modality weighting."""

    def __init__(self, dim, n_modalities, dropout):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout))
            for _ in range(n_modalities)
        )
        self.router = nn.Sequential(
            nn.Linear(n_modalities * (dim + 1), 256),
            nn.GELU(),
            nn.Linear(256, n_modalities),
        )

    def forward(self, tokens, mask):
        scores = self.router(torch.cat([tokens.flatten(1), mask.to(tokens.dtype)], dim=1))
        weights = scores.float().masked_fill(~mask, float("-inf")).softmax(dim=1).to(tokens.dtype)
        features = torch.stack([expert(tokens[:, i]) for i, expert in enumerate(self.experts)], dim=1)
        return (features * weights.unsqueeze(-1)).sum(dim=1), weights


class SlideFusion(nn.Module):
    def __init__(self, method, dim, n_modalities, primary, heads, dropout):
        super().__init__()
        if method == "concat":
            self.fusion = ConcatFusion(dim, n_modalities, dropout)
        elif method == "gated":
            self.fusion = GatedResidualFusion(dim, n_modalities, primary, dropout)
        elif method == "low_rank":
            self.fusion = LowRankFusion(dim, n_modalities, dropout)
        elif method == "bottleneck":
            self.fusion = BottleneckFusion(dim, n_modalities, heads, dropout)
        elif method == "modality_moe":
            self.fusion = ModalityExpertFusion(dim, n_modalities, dropout)
        else:
            raise ValueError(f"Unknown fusion type: {method}")

    def forward(self, tokens, token_mask=None):
        if token_mask is None:
            token_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        if (~token_mask.any(dim=1)).any():
            raise ValueError("At least one modality must be available.")
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0)
        if isinstance(self.fusion, ModalityExpertFusion):
            return self.fusion(tokens, token_mask)
        return self.fusion(tokens, token_mask), None
