"""Main model: Transformer denoiser with a Normal/Fault head (Youssef).

Shared model format (team rule 3):
    forward(x [B,1024,6]) -> (x_hat [B,1024,6], logits [B,1024,2] or None)
Input and output are in normalized units (norm_stats.npz); evaluation converts back to m/s^2 and rad/s.

Three parts:
  1. Encoder  = conv stem (local features, 1024 -> 256 time steps) + 4-layer Transformer encoder
               (8 heads, width 256) that relates every part of the window to every other part.
  2. Decoder  = transposed convolutions back to 1024 samples, with U-Net skips from the stem.
               It predicts the VIBRATION and subtracts it from the input (residual learning).
  3. Fault head = per-sample Normal/Fault logits from the decoder features.
"""
import torch
import torch.nn as nn


def conv_block(c_in, c_out, k, stride=1):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, stride, k // 2), nn.GroupNorm(8, c_out), nn.GELU())


class TransformerDenoiser(nn.Module):
    def __init__(self, in_ch=6, window=1024, d_model=256, n_heads=8, n_layers=4, d_ff=1024,
                 dropout=0.1, fault_head=True, n_classes=2):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, window=window, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                        d_ff=d_ff, dropout=dropout, fault_head=fault_head, n_classes=n_classes)
        # 1a. conv stem: 1024 -> 512 -> 256 time steps. Convolutions see local shape (one vibration cycle at
        #     50-200 Hz is 5-19 samples) and shorten the sequence 4x, so attention costs 16x less.
        self.stem0 = conv_block(in_ch, 64, 7)              # [B,64,1024]
        self.stem1 = conv_block(64, 128, 5, stride=2)      # [B,128,512]
        self.stem2 = conv_block(128, d_model, 5, stride=2)  # [B,256,256]
        n_tok = window // 4
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))   # learned position (time) embedding
        nn.init.trunc_normal_(self.pos, std=0.02)
        # 1b. Transformer encoder: global context over the whole 1.07 s window
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)
        # 2. denoising decoder: 256 -> 512 -> 1024 with skips from the stem
        self.up1 = nn.ConvTranspose1d(d_model, 128, 4, 2, 1)
        self.dec1 = conv_block(128 + 128, 128, 5)
        self.up2 = nn.ConvTranspose1d(128, 64, 4, 2, 1)
        self.dec2 = conv_block(64 + 64, 64, 5)
        self.out = nn.Conv1d(64, in_ch, 1)                 # predicted vibration (then subtracted from the input)

        # 3. Fault head: per-sample Normal/Fault logits
        self.fault = nn.Sequential(conv_block(64, 64, 9), nn.Conv1d(64, n_classes, 1)) if fault_head else None

    def forward(self, x):                                  # x [B,1024,6]
        h = x.transpose(1, 2)                              # [B,6,1024]
        s0 = self.stem0(h); s1 = self.stem1(s0); s2 = self.stem2(s1)
        z = s2.transpose(1, 2) + self.pos                  # [B,256,256] tokens
        z = self.enc_norm(self.encoder(z)).transpose(1, 2)  # [B,256,256]
        d = self.dec1(torch.cat([self.up1(z), s1], 1))     # [B,128,512]
        d = self.dec2(torch.cat([self.up2(d), s0], 1))     # [B,64,1024]
        v_hat = self.out(d)                                # [B,6,1024]
        x_hat = (h - v_hat).transpose(1, 2)                # clean = corrupted - vibration
        logits = self.fault(d).transpose(1, 2) if self.fault is not None else None
        return x_hat, logits
