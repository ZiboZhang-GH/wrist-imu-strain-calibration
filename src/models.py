"""Capacity-matched temporal decoders matching the manuscript experiments:
Multi-Scale Temporal Encoder (MTE) with optional 3-stage FiLM reference encoder
and Dilated 1D-TCN backbone.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ConvNormAct(nn.Module):
    """1D convolution (no bias) followed by BatchNorm1d and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualTemporalBlock(nn.Module):
    """Two-convolution 1D residual block used inside each MTE branch and EF context encoder."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dropout(self.act(self.bn1(self.conv1(x))))
        x = self.dropout(self.bn2(self.conv2(x)))
        return self.act(x + residual)


class MultiScaleTemporalEncoder(nn.Module):
    """Parallel three-branch residual 1D convolutional encoder (kernels 3, 5, 7; 2 blocks/branch)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 83,
        out_channels: int = 96,
        kernels: Sequence[int] = (3, 5, 7),
        blocks_per_branch: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = ConvNormAct(in_channels, hidden_channels, kernel_size=1)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ResidualTemporalBlock(
                            channels=hidden_channels,
                            kernel_size=kernel_size,
                            dropout=dropout,
                        )
                        for _ in range(blocks_per_branch)
                    ]
                )
                for kernel_size in kernels
            ]
        )
        self.merge = nn.Sequential(
            nn.Conv1d(hidden_channels * len(kernels), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        merged = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.merge(merged)


class SessionCalibrationEncoder(nn.Module):
    """Three-stage convolutional reference encoder mapping a 4x240 context sequence to a 32-D embedding."""

    def __init__(self, in_channels: int = 4, embedding_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvNormAct(in_channels, 24, kernel_size=5),
            ResidualTemporalBlock(24, kernel_size=5, dropout=0.05),
            ConvNormAct(24, 32, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(32, embedding_dim)

    def forward(self, calibration: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(calibration).squeeze(-1))


class FiLMModulator(nn.Module):
    """Feature-wise linear modulation: (1 + gamma(c)) * H + beta(c)."""

    def __init__(self, embedding_dim: int = 32, feature_dim: int = 96) -> None:
        super().__init__()
        self.affine = nn.Linear(embedding_dim, feature_dim * 2)

    def forward(self, features: torch.Tensor, session_embedding: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.affine(session_embedding).chunk(2, dim=1)
        return features * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class GlobalPoolingHead(nn.Module):
    """Concatenated temporal average/max pooling followed by a 2-layer MLP classifier."""

    def __init__(self, in_channels: int, hidden_channels: int = 48, num_classes: int = 8) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.head(pooled)


class MultiScaleTemporalClassifier(nn.Module):
    """Capacity-matched MTE classifier for Strain Only (449,582 params), Pure IMU (470,548),
    IMU + Radial/Ulnar (449,914), Dual 3-s C3 (450,080), and Full-Ref. EF (466,224).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 8,
        hidden_width: int = 83,
        out_width: int = 96,
        use_film: bool = False,
        context_channels: int = 4,
        embedding_dim: int = 32,
    ) -> None:
        super().__init__()
        self.use_film = use_film
        self.encoder = MultiScaleTemporalEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_width,
            out_channels=out_width,
        )
        if use_film:
            self.calibration_encoder = SessionCalibrationEncoder(
                in_channels=context_channels,
                embedding_dim=embedding_dim,
            )
            self.session_modulation = FiLMModulator(
                embedding_dim=embedding_dim,
                feature_dim=out_width,
            )
        self.classifier = GlobalPoolingHead(out_width, hidden_channels=48, num_classes=num_classes)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        h = self.encoder(x)
        if self.use_film and context is not None:
            ctx_emb = self.calibration_encoder(context)
            h = self.session_modulation(h, ctx_emb)
        return self.classifier(h)


class DilatedResBlock1D(nn.Module):
    """Single residual block for the capacity-matched dilated 1D-TCN comparator."""

    def __init__(self, ch: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DilatedTCNClassifier(nn.Module):
    """Four-block dilated 1D-TCN (kernel 5, dilations 1, 2, 4, 8; receptive field 121 samples).
    Matches manuscript parameter counts: width=105 for Pure IMU (6ch, 454,040 params) and
    width=104 for Dual 3-s C3 (10ch, 445,976 params).
    """

    def __init__(self, in_channels: int, width: int = 104, num_classes: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=1, bias=False),
            nn.BatchNorm1d(width),
            nn.GELU(),
            DilatedResBlock1D(width, kernel_size=5, dilation=1, dropout=0.1),
            DilatedResBlock1D(width, kernel_size=5, dilation=2, dropout=0.1),
            DilatedResBlock1D(width, kernel_size=5, dilation=4, dropout=0.1),
            DilatedResBlock1D(width, kernel_size=5, dilation=8, dropout=0.1),
        )
        self.classifier = GlobalPoolingHead(width, hidden_channels=48, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))
