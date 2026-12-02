# -*- coding: utf-8 -*-
"""SSP-MFN: Social-Skill Prediction via Modality-gated Fusion Network.

Exact reference implementation matching the reported 56,548-parameter architecture:
  - Input dimensions: d_audio=30, d_meta=11, d_part=14 (total D=55)
  - Latent dimension: d_model=64
  - Two-layer ModalProjectors with LayerNorm, GELU, Dropout
  - Per-scale softmax modality attention (alpha_{k,j}) + sigmoid throughput gate (g_{k,j})
  - Group-conditioned 1D AdaIN normalization (Embed(3, 8) -> Linear(8, 128))
  - Six independent two-layer regression heads (64 -> 32 -> 1)

Also includes all ablation variants, active capacity-matched Self-AdaIN control,
and exact layer-by-layer parameter breakdown auditing.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalProjector(nn.Module):
    """Two-layer MLP projecting each modality into shared d_model space."""

    def __init__(self, in_dim: int, hidden: int = 64, p_drop: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(p_drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusionLayer(nn.Module):
    """Dimension-level gated modality routing layer.

    For each target dimension k in {1..K} and modality j in {a, m, p}:
      a_{k,j} = w_k^T tanh(W_k z_j + b_k)
      alpha_{k,j} = softmax_j(a_{k,j})
      g_{k,j} = sigmoid(u_k^T z_j + c_k)
      f_k = sum_j alpha_{k,j} * g_{k,j} * z_j
    """

    def __init__(self, d_model: int = 64, n_modalities: int = 3, n_scales: int = 6):
        super().__init__()
        self.d_model = d_model
        self.n_modalities = n_modalities
        self.n_scales = n_scales

        self.W_attn = nn.Parameter(torch.randn(n_scales, d_model, d_model) * 0.02)
        self.b_attn = nn.Parameter(torch.zeros(n_scales, d_model))
        self.w_attn = nn.Parameter(torch.randn(n_scales, d_model) * 0.02)
        self.u_gate = nn.Parameter(torch.randn(n_scales, d_model) * 0.02)
        self.c_gate = nn.Parameter(torch.zeros(n_scales))

    def forward(self, z_list: list[torch.Tensor], return_weights: bool = False):
        Z = torch.stack(z_list, dim=1)  # [B, J, D]
        Wz = torch.tanh(
            torch.einsum("bjd,kdo->bkjo", Z, self.W_attn) + self.b_attn[None, :, None, :]
        )
        a = torch.einsum("bkjd,kd->bkj", Wz, self.w_attn)
        alpha = F.softmax(a, dim=-1)
        g_score = torch.einsum("bjd,kd->bkj", Z, self.u_gate) + self.c_gate[None, :, None]
        g = torch.sigmoid(g_score)
        weights = alpha * g
        f = torch.einsum("bkj,bjd->bkd", weights, Z)
        if return_weights:
            z_norms = torch.linalg.norm(Z, dim=-1)  # [B, J]
            return f, alpha, g, z_norms
        return f


class CulturalAdaIN(nn.Module):
    """Group-conditioned 1D Adaptive Instance Normalization (AdaIN form)."""

    def __init__(self, feat_dim: int = 64, n_ethnic: int = 3, emb_dim: int = 8):
        super().__init__()
        self.embed = nn.Embedding(n_ethnic, emb_dim)
        self.to_affine = nn.Linear(emb_dim, feat_dim * 2)

    def forward(self, h: torch.Tensor, ethnic_id: torch.Tensor) -> torch.Tensor:
        mu = h.mean(dim=-1, keepdim=True)
        sigma = h.var(dim=-1, keepdim=True, unbiased=False).add(1e-5).sqrt()
        h_norm = (h - mu) / sigma
        e = self.embed(ethnic_id)
        gamma, beta = self.to_affine(e).chunk(2, dim=-1)
        return (1.0 + gamma) * h_norm + beta


class CulturalFiLM(nn.Module):
    """Unnormalized group-conditioned affine modulation (FiLM)."""

    def __init__(self, feat_dim: int = 64, n_ethnic: int = 3, emb_dim: int = 8):
        super().__init__()
        self.embed = nn.Embedding(n_ethnic, emb_dim)
        self.to_affine = nn.Linear(emb_dim, feat_dim * 2)

    def forward(self, h: torch.Tensor, ethnic_id: torch.Tensor) -> torch.Tensor:
        e = self.embed(ethnic_id)
        gamma, beta = self.to_affine(e).chunk(2, dim=-1)
        return (1.0 + gamma) * h + beta


class SelfConditionedAdaIN(nn.Module):
    """Active capacity-matched Self-AdaIN control without any group label.

    Generates sample-level (gamma, beta) dynamically from the normalized latent
    representation itself through an active bottleneck MLP (64 -> 8 -> 128),
    keeping all affine weights functionally active during forward & backward passes.
    """

    def __init__(self, feat_dim: int = 64, bottleneck_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, feat_dim * 2),
        )

    def forward(self, h: torch.Tensor, ethnic_id: torch.Tensor | None = None) -> torch.Tensor:
        mu = h.mean(dim=-1, keepdim=True)
        sigma = h.var(dim=-1, keepdim=True, unbiased=False).add(1e-5).sqrt()
        h_norm = (h - mu) / sigma
        gamma, beta = self.net(h_norm).chunk(2, dim=-1)
        return (1.0 + gamma) * h_norm + beta


class SSPMFN(nn.Module):
    """Full SSP-MFN architecture (default d_model=64 -> exact 56,548 parameters)."""

    def __init__(
        self,
        d_audio: int = 30,
        d_meta: int = 11,
        d_part: int = 14,
        d_model: int = 64,
        n_ethnic: int = 3,
        n_scales: int = 6,
        emb_dim: int = 8,
        p_drop: float = 0.25,
        use_adain: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.n_scales = n_scales
        self.d_model = d_model
        self.use_adain = use_adain
        self.use_gate = use_gate

        self.proj_audio = ModalProjector(d_audio, d_model, p_drop)
        self.proj_meta = ModalProjector(d_meta, d_model, p_drop)
        self.proj_part = ModalProjector(d_part, d_model, p_drop)
        self.fusion = GatedFusionLayer(d_model, n_modalities=3, n_scales=n_scales)
        self.adain = CulturalAdaIN(d_model, n_ethnic=n_ethnic, emb_dim=emb_dim)

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(p_drop),
                nn.Linear(d_model // 2, 1),
            )
            for _ in range(n_scales)
        ])

    def forward(
        self,
        x_audio: torch.Tensor,
        x_meta: torch.Tensor,
        x_part: torch.Tensor,
        ethnic_id: torch.Tensor,
        return_weights: bool = False,
        mask: dict[str, bool] | None = None,
    ):
        z_audio = self.proj_audio(x_audio)
        z_meta = self.proj_meta(x_meta)
        z_part = self.proj_part(x_part)

        if mask is not None:
            if not mask.get("audio", True):
                z_audio = torch.zeros_like(z_audio)
            if not mask.get("meta", True):
                z_meta = torch.zeros_like(z_meta)
            if not mask.get("part", True):
                z_part = torch.zeros_like(z_part)

        z_list = [z_audio, z_meta, z_part]

        if self.use_gate:
            if return_weights:
                f, alpha, g, z_norms = self.fusion(z_list, return_weights=True)
            else:
                f = self.fusion(z_list)
                alpha = g = z_norms = None
        else:
            z_mean = torch.stack(z_list, dim=1).mean(dim=1)
            f = z_mean.unsqueeze(1).expand(-1, self.n_scales, -1)
            alpha = g = z_norms = None

        preds = []
        for k in range(self.n_scales):
            fk = f[:, k, :]
            if self.use_adain:
                fk = self.adain(fk, ethnic_id)
            preds.append(self.heads[k](fk))
        y_hat = torch.cat(preds, dim=-1)

        if return_weights:
            return y_hat, alpha, g, z_norms
        return y_hat


class SSPMFNVariant(nn.Module):
    """Configurable SSP-MFN supporting all ablations and active capacity controls:
      - full: complete SSP-MFN (softmax attention + sigmoid gate + grouped AdaIN)
      - no_softmax_attn: sigmoid gate only (g_{k,j}/3) + grouped AdaIN
      - no_gate: uniform mean pooling + grouped AdaIN
      - film: softmax+sigmoid gate + unnormalized FiLM
      - no_adain: softmax+sigmoid gate + standard LayerNorm(64)
      - plain: mean pooling + standard LayerNorm(64)
      - concat_mlp: flat concatenation MLP + standard LayerNorm(64)
      - zero_embed: frozen zero embedding + trainable bias b_aff (C2_const)
      - self_cond_adain: active SelfConditionedAdaIN with zero group label (C2_self_cond)
    """

    def __init__(
        self,
        d_audio: int = 30,
        d_meta: int = 11,
        d_part: int = 14,
        d_model: int = 64,
        n_ethnic: int = 3,
        n_scales: int = 6,
        emb_dim: int = 8,
        p_drop: float = 0.25,
        variant: str = "full",
    ):
        super().__init__()
        self.variant = variant
        self.n_scales = n_scales
        self.d_model = d_model

        if variant == "concat_mlp":
            self.flat_net = nn.Sequential(
                nn.Linear(d_audio + d_meta + d_part, d_model * 2),
                nn.LayerNorm(d_model * 2),
                nn.GELU(),
                nn.Dropout(p_drop),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(p_drop),
            )
        else:
            self.proj_audio = ModalProjector(d_audio, d_model, p_drop)
            self.proj_meta = ModalProjector(d_meta, d_model, p_drop)
            self.proj_part = ModalProjector(d_part, d_model, p_drop)
            if variant not in ("no_gate", "plain"):
                self.fusion = GatedFusionLayer(d_model, n_modalities=3, n_scales=n_scales)

        if variant in ("full", "no_softmax_attn", "no_gate", "zero_embed"):
            self.cond = CulturalAdaIN(d_model, n_ethnic=n_ethnic, emb_dim=emb_dim)
            if variant == "zero_embed":
                nn.init.zeros_(self.cond.embed.weight)
                self.cond.embed.weight.requires_grad = False
        elif variant == "film":
            self.cond = CulturalFiLM(d_model, n_ethnic=n_ethnic, emb_dim=emb_dim)
        elif variant == "self_cond_adain":
            self.cond = SelfConditionedAdaIN(d_model, bottleneck_dim=emb_dim)
        elif variant in ("no_adain", "plain", "concat_mlp"):
            self.cond = nn.LayerNorm(d_model)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(p_drop),
                nn.Linear(d_model // 2, 1),
            )
            for _ in range(n_scales)
        ])

    def forward(self, x_audio: torch.Tensor, x_meta: torch.Tensor, x_part: torch.Tensor, ethnic_id: torch.Tensor):
        if self.variant == "concat_mlp":
            h = self.flat_net(torch.cat([x_audio, x_meta, x_part], dim=-1))
            f = h.unsqueeze(1).expand(-1, self.n_scales, -1)
        else:
            za = self.proj_audio(x_audio)
            zm = self.proj_meta(x_meta)
            zp = self.proj_part(x_part)
            z_list = [za, zm, zp]
            if self.variant in ("no_gate", "plain"):
                z_mean = torch.stack(z_list, dim=1).mean(dim=1)
                f = z_mean.unsqueeze(1).expand(-1, self.n_scales, -1)
            elif self.variant == "no_softmax_attn":
                Z = torch.stack(z_list, dim=1)
                g_score = torch.einsum("bjd,kd->bkj", Z, self.fusion.u_gate) + self.fusion.c_gate[None, :, None]
                g = torch.sigmoid(g_score) / 3.0
                f = torch.einsum("bkj,bjd->bkd", g, Z)
            else:
                f = self.fusion(z_list)

        preds = []
        for k in range(self.n_scales):
            fk = f[:, k, :]
            if isinstance(self.cond, nn.LayerNorm):
                fk = self.cond(fk)
            else:
                fk = self.cond(fk, ethnic_id)
            preds.append(self.heads[k](fk))
        return torch.cat(preds, dim=-1)


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def layer_parameter_breakdown(model: nn.Module) -> dict:
    """Return exact module-by-module parameter breakdown for reproducibility audits."""
    children = {}
    for name, mod in model.named_children():
        children[name] = {
            "trainable_params": count_params(mod, trainable_only=True),
            "total_params": count_params(mod, trainable_only=False),
            "sublayers": {
                sub_name: int(p.numel())
                for sub_name, p in mod.named_parameters()
            },
        }
    return {
        "total_trainable_params": count_params(model, trainable_only=True),
        "total_all_params": count_params(model, trainable_only=False),
        "modules": children,
    }


if __name__ == "__main__":
    m = SSPMFN(d_audio=30, d_meta=11, d_part=14, d_model=64)
    bd = layer_parameter_breakdown(m)
    print("Total SSPMFN params:", bd["total_trainable_params"])
    for k, v in bd["modules"].items():
        print(f"  {k}: {v['trainable_params']}")
    assert bd["total_trainable_params"] == 56548, f"Expected 56548, got {bd['total_trainable_params']}"
