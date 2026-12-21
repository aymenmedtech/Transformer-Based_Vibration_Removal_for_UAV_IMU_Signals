"""Shared loss for every trained model (team rule 3):
    L = w_time * MSE(x_hat, x) + w_freq * STFT log-magnitude L1 + w_fault * weighted cross-entropy
All terms on normalized signals. Set w_freq = 0 for ablation 1; models without a Fault head return
logits = None and the Fault term is skipped (ablation 2 / denoise-only baselines).
"""
import torch
import torch.nn.functional as F


def stft_logmag(x, n_fft=128, hop=32):
    """x [B,T,C] -> log(1+|STFT|) [B*C, F, frames]."""
    B, T, C = x.shape
    sig = x.float().transpose(1, 2).reshape(B * C, T)
    win = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(sig, n_fft, hop, window=win, return_complex=True, center=True)
    return torch.log1p(X.abs())


class SharedLoss:
    def __init__(self, w_time=1.0, w_freq=0.5, w_fault=0.2, class_weights=(1.0, 1.0), n_fft=128, hop=32):
        self.w_time, self.w_freq, self.w_fault = w_time, w_freq, w_fault
        self.cw = torch.tensor(class_weights, dtype=torch.float32)
        self.n_fft, self.hop = n_fft, hop

    def __call__(self, x_hat, logits, target, y):
        x_hat, target = x_hat.float(), target.float()
        parts = {"time": F.mse_loss(x_hat, target)}
        parts["freq"] = (F.l1_loss(stft_logmag(x_hat, self.n_fft, self.hop), stft_logmag(target, self.n_fft, self.hop))
                         if self.w_freq > 0 else x_hat.new_zeros(()))
        if logits is not None and self.w_fault > 0:
            parts["fault"] = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1).long(),
                                             weight=self.cw.to(logits.device))
        else:
            parts["fault"] = x_hat.new_zeros(())
        total = self.w_time * parts["time"] + self.w_freq * parts["freq"] + self.w_fault * parts["fault"]
        return total, {k: float(v.detach()) for k, v in parts.items()}
