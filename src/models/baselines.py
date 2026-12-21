"""Comparison models that follow the shared [B, T, 6] model interface."""

import torch.nn as nn


class CNNAE(nn.Module):
    """Small convolutional autoencoder without a fault-classification head."""

    def __init__(self, c=6):
        super().__init__()
        self.cfg = {"c": c}
        self.enc = nn.Sequential(
            nn.Conv1d(c, 32, 7, 2, 3),
            nn.GELU(),
            nn.Conv1d(32, 64, 7, 2, 3),
            nn.GELU(),
            nn.Conv1d(64, 128, 7, 2, 3),
            nn.GELU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 4, 2, 1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, 4, 2, 1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 32, 4, 2, 1),
            nn.GELU(),
            nn.Conv1d(32, c, 7, 1, 3),
        )

    def forward(self, x):
        cleaned = self.dec(self.enc(x.transpose(1, 2)))
        return cleaned.transpose(1, 2), None


class BiGRUDenoiser(nn.Module):
    """Bidirectional GRU denoiser with a per-timestep Normal/Fault head."""

    def __init__(self, c=6, hidden=128, layers=2, width=64):
        super().__init__()
        self.cfg = {"c": c, "hidden": hidden, "layers": layers, "width": width}
        self.stem = nn.Sequential(nn.Conv1d(c, width, 7, 2, 3), nn.GELU())
        self.gru = nn.GRU(
            width,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
        )
        self.up = nn.Sequential(
            nn.ConvTranspose1d(2 * hidden, width, 4, 2, 1),
            nn.GELU(),
            nn.Conv1d(width, width, 5, 1, 2),
            nn.GELU(),
        )
        self.out = nn.Conv1d(width, c, 1)
        self.fault = nn.Conv1d(width, 2, 1)

    def forward(self, x):
        features = self.stem(x.transpose(1, 2))
        features, _ = self.gru(features.transpose(1, 2))
        features = self.up(features.transpose(1, 2))
        return (
            self.out(features).transpose(1, 2),
            self.fault(features).transpose(1, 2),
        )
