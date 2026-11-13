"""Quantile (pinball) loss."""
import torch


def pinball_loss(pred, target, quantiles):
    """pred: (B, H, Q) predicted quantiles, target: (B, H). Returns a scalar."""
    q = torch.tensor(quantiles, dtype=pred.dtype, device=pred.device).view(1, 1, -1)
    err = target.unsqueeze(-1) - pred
    return torch.maximum(q * err, (q - 1) * err).mean()
