"""Grid-level multimodal MoE components for StripNet-S + SparK."""

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


NUM_MODALITIES = 3
RGB, SAR, IR = 0, 1, 2


@dataclass
class _MoEContext:
    modality: Optional[torch.Tensor] = None
    active_b1ff: Optional[torch.Tensor] = None
    aux_losses: List[torch.Tensor] = field(default_factory=list)
    metrics: List[dict] = field(default_factory=list)


_context = _MoEContext()


def begin_moe_forward(modality, active_b1ff):
    _context.modality = modality
    _context.active_b1ff = active_b1ff
    _context.aux_losses = []
    _context.metrics = []


def finish_moe_forward(reference):
    if _context.aux_losses:
        aux_loss = torch.stack(_context.aux_losses).mean()
    else:
        aux_loss = reference.new_zeros(())
    metrics = list(_context.metrics)
    _context.modality = None
    _context.active_b1ff = None
    _context.aux_losses = []
    _context.metrics = []
    return aux_loss, metrics


def _active_at(height, width, device):
    active = _context.active_b1ff
    if active is None:
        return None
    active = active.to(device=device, dtype=torch.float32)
    return F.interpolate(active, size=(height, width), mode="nearest").bool()


class ModalityInputAdapter(nn.Module):
    """Map scalar SAR/IR inputs into the RGB backbone feature space."""

    def __init__(self):
        super().__init__()
        self.sar = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=True)
        self.ir = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        for adapter in (self.sar, self.ir):
            nn.init.zeros_(adapter.weight)
            nn.init.zeros_(adapter.bias)
            with torch.no_grad():
                adapter.weight[:, 0, 1, 1] = 1.0

    def forward(self, x, modality):
        modality = modality.to(device=x.device, dtype=torch.long)
        if modality.ndim != 1 or modality.shape[0] != x.shape[0]:
            raise ValueError(
                f"modality must be [B], got {tuple(modality.shape)} for B={x.shape[0]}"
            )
        if x.shape[1] == 1:
            # Scalar downstream loaders may naturally emit Bx1xHxW.  Keep a
            # three-channel placeholder so the vectorized mixed-modality path
            # remains identical to pre-training.
            rgb = torch.cat((x, torch.zeros_like(x), torch.zeros_like(x)), dim=1)
        elif x.shape[1] == 3:
            rgb = x
        else:
            raise ValueError(f"expected one or three input channels, got {x.shape[1]}")
        scalar = x[:, :1]
        candidates = torch.stack((rgb, self.sar(scalar), self.ir(scalar)), dim=1)
        selector = F.one_hot(modality, num_classes=NUM_MODALITIES).to(x.dtype)
        return (candidates * selector[:, :, None, None, None]).sum(dim=1)


class GridMoEProjection(nn.Module):
    """Original fc2 plus modality and collaborative residual experts.

    All experts execute to keep DDP with ``find_unused_parameters=False``
    stable. Top-k gates suppress non-selected collaborative outputs. Newly
    added expert projections are zero-initialized, so the initial function is
    exactly the original shared fc2 projection.
    """

    def __init__(self, shared, in_channels, out_channels, num_collaborative=4,
                 top_k=2, specialist_scale=1.0, collaborative_scale=1.0):
        super().__init__()
        if not 1 <= top_k <= num_collaborative:
            raise ValueError("top_k must be between 1 and num_collaborative")
        self.shared = shared
        self.modality_experts = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 1)
            for _ in range(NUM_MODALITIES)
        ])
        self.collaborative_experts = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 1)
            for _ in range(num_collaborative)
        ])
        self.router = nn.Conv2d(in_channels, num_collaborative, 1)
        self.modality_bias = nn.Embedding(NUM_MODALITIES, num_collaborative)
        self.num_collaborative = num_collaborative
        self.top_k = top_k
        self.specialist_scale = float(specialist_scale)
        self.collaborative_scale = float(collaborative_scale)
        self.reset_new_parameters()

    def reset_new_parameters(self):
        for expert in list(self.modality_experts) + list(self.collaborative_experts):
            nn.init.zeros_(expert.weight)
            nn.init.zeros_(expert.bias)
        nn.init.normal_(self.router.weight, std=1e-3)
        nn.init.zeros_(self.router.bias)
        nn.init.zeros_(self.modality_bias.weight)

    def _balance_loss(self, probabilities, top_indices, active):
        # BCHW -> N,E using active, unmasked spatial positions only.
        probs_bhwe = probabilities.permute(0, 2, 3, 1)
        top_bhwk = top_indices.permute(0, 2, 3, 1)
        if active is not None:
            valid = active[:, 0]
            probs_ne = probs_bhwe[valid]
            top_nk = top_bhwk[valid]
        else:
            probs_ne = probs_bhwe.reshape(-1, self.num_collaborative)
            top_nk = top_bhwk.reshape(-1, self.top_k)
        if probs_ne.numel() == 0:
            return probabilities.new_zeros(()), probabilities.new_zeros(self.num_collaborative)
        importance = probs_ne.mean(dim=0)
        assignment = F.one_hot(
            top_nk, num_classes=self.num_collaborative
        ).to(probabilities.dtype).mean(dim=(0, 1))
        balance = self.num_collaborative * torch.sum(importance * assignment.detach())
        return balance, assignment

    def forward(self, x):
        batch, _, height, width = x.shape
        modality = _context.modality
        if modality is None:
            modality = torch.zeros(batch, dtype=torch.long, device=x.device)
        else:
            modality = modality.to(device=x.device, dtype=torch.long)

        shared = self.shared(x)
        specialist_outputs = torch.stack(
            [expert(x) for expert in self.modality_experts], dim=1
        )
        modality_selector = F.one_hot(
            modality, num_classes=NUM_MODALITIES
        ).to(x.dtype)
        specialist = (
            specialist_outputs * modality_selector[:, :, None, None, None]
        ).sum(dim=1)

        logits = self.router(x)
        logits = logits + self.modality_bias(modality)[:, :, None, None]
        probabilities = logits.softmax(dim=1)
        top_values, top_indices = probabilities.topk(self.top_k, dim=1)
        top_values = top_values / top_values.sum(dim=1, keepdim=True).clamp_min(1e-6)
        gates = torch.zeros_like(probabilities).scatter_(1, top_indices, top_values)
        collaborative_outputs = torch.stack(
            [expert(x) for expert in self.collaborative_experts], dim=1
        )
        collaborative = (collaborative_outputs * gates[:, :, None]).sum(dim=1)

        active = _active_at(height, width, x.device)
        balance, assignment = self._balance_loss(
            probabilities, top_indices, active
        )
        _context.aux_losses.append(balance)
        _context.metrics.append({
            "assignment": assignment.detach(),
            "entropy": (
                -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=1)
            ).mean().detach(),
        })
        return (
            shared
            + self.specialist_scale * specialist
            + self.collaborative_scale * collaborative
        )


def inject_grid_moe(backbone, stages=(3, 4), num_collaborative=4, top_k=2,
                    specialist_scale=1.0, collaborative_scale=1.0):
    """Replace StripNet MLP fc2 modules in the selected one-based stages."""
    injected = []
    for stage in stages:
        blocks = getattr(backbone, f"block{stage}")
        for block_index, block in enumerate(blocks):
            original = block.mlp.fc2
            block.mlp.fc2 = GridMoEProjection(
                shared=original,
                in_channels=original.in_channels,
                out_channels=original.out_channels,
                num_collaborative=num_collaborative,
                top_k=top_k,
                specialist_scale=specialist_scale,
                collaborative_scale=collaborative_scale,
            )
            injected.append(f"stage{stage}.block{block_index}")
    return injected
