"""Deep models. Both output (batch, output_hours, n_quantiles).

What the raw network output MEANS depends on two flags (both stored in the checkpoint):
- window_scale=False: output is PM2.5 in SCALED units (global train-only scaler). With residual=True the
  model adds the last observed (scaled) PM2.5, i.e. it learns the CHANGE from now.
- window_scale=True (needs residual): output is a NORMALISED DELTA d. In ug/m3: last_pm + pm_scale * d.
  The residual is then applied in ug/m3 inside `to_ugm3_quantiles`, not inside the network.
ALWAYS use `to_ugm3_quantiles` before any metric, plot, alert or dashboard - it handles both cases.

n_future > 0 switches on the known-future-weather branch (Change G). With n_future = 0 the modules are
created in exactly the same order as before, so the same seed gives the same weights as the old code.
"""
import numpy as np
import torch
import torch.nn as nn

from src.features import TARGET_INDEX

DEC_HIDDEN = 64
MLP_WIDTH = 128


class LSTMForecaster(nn.Module):
    """LSTM encoder (optionally with a small decoder over future weather) giving 24 x 3 quantiles."""
    def __init__(self, n_features, hidden, layers, out_len, n_q, dropout=0.1, residual: bool = False,
                 window_scale: bool = False, n_future: int = 0):
        super().__init__()
        self.out_len, self.n_q, self.residual = out_len, n_q, residual
        self.window_scale, self.n_future = window_scale, n_future
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        if n_future:
            self.bridge_h = nn.Linear(hidden, DEC_HIDDEN) if hidden != DEC_HIDDEN else nn.Identity()
            self.bridge_c = nn.Linear(hidden, DEC_HIDDEN) if hidden != DEC_HIDDEN else nn.Identity()
            self.decoder = nn.LSTM(n_future, DEC_HIDDEN, 1, batch_first=True)
            self.step_head = nn.Linear(DEC_HIDDEN, n_q)
        else:
            self.head = nn.Linear(hidden, out_len * n_q)

    def forward(self, x, x_future=None):
        """Map input windows (and optional future weather) to quantile outputs."""
        out, (h, c) = self.lstm(x)
        if self.n_future:
            h0 = self.bridge_h(h[-1]).unsqueeze(0)
            c0 = self.bridge_c(c[-1]).unsqueeze(0)
            dec, _ = self.decoder(x_future, (h0, c0))
            out = self.step_head(dec)
        else:
            out = self.head(out[:, -1]).view(-1, self.out_len, self.n_q)
        if self.residual and not self.window_scale:
            out = out + x[:, -1:, 0:1]
        return out


class CNNForecaster(nn.Module):
    """Temporal CNN: dilated 1-D convolutions along the TIME axis (no images involved)."""

    def __init__(self, n_features, hidden, layers, out_len, n_q, dropout=0.1, residual: bool = False,
                 window_scale: bool = False, n_future: int = 0):
        super().__init__()
        self.out_len, self.n_q, self.residual = out_len, n_q, residual
        self.window_scale, self.n_future = window_scale, n_future
        blocks, ch = [], n_features
        for i in range(layers + 2):
            d = 2 ** i
            blocks += [nn.Conv1d(ch, hidden, kernel_size=3, padding=d, dilation=d),
                       nn.ReLU(), nn.Dropout(dropout)]
            ch = hidden
        self.conv = nn.Sequential(*blocks)
        if n_future:
            self.mlp = nn.Sequential(nn.Linear(hidden * 2 + out_len * n_future, MLP_WIDTH), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(MLP_WIDTH, out_len * n_q))
        else:
            self.head = nn.Linear(hidden * 2, out_len * n_q)

    def forward(self, x, x_future=None):
        """Map input windows (and optional future weather) to quantile outputs."""
        h = self.conv(x.transpose(1, 2))
        feats = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
        if self.n_future:
            out = self.mlp(torch.cat([feats, x_future.flatten(1)], dim=1)).view(-1, self.out_len, self.n_q)
        else:
            out = self.head(feats).view(-1, self.out_len, self.n_q)
        if self.residual and not self.window_scale:
            out = out + x[:, -1:, 0:1]
        return out


def build_model(name, n_features, cfg, residual: bool = False, window_scale: bool = False, n_future: int = 0):
    """Create an LSTM or CNN forecaster with the sizes from config and the given flags."""
    if window_scale and not residual:
        raise ValueError("window_scale requires residual=True (--window-scale needs --residual)")
    t = cfg["training"]
    kwargs = dict(n_features=n_features, hidden=t["hidden"], layers=t["layers"],
                  out_len=cfg["window"]["output_hours"], n_q=len(cfg["quantiles"]), dropout=t["dropout"],
                  residual=residual, window_scale=window_scale, n_future=n_future)
    models = {"lstm": LSTMForecaster, "cnn": CNNForecaster}
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(models)}")
    return models[name](**kwargs)


def to_ugm3_quantiles(out, last_pm, pm_scale, scaler, window_scale):
    """out: (B, H, Q) raw network output (torch). last_pm, pm_scale: (B,) ug/m3. Returns (B, H, Q) ug/m3,
    sorted along Q so the 10th <= 50th <= 90th percentile (quantiles never cross).
    For window_scale, pm_scale > 0, so sorting before or after the affine map gives the same result."""
    if window_scale:
        q = last_pm.view(-1, 1, 1) + pm_scale.view(-1, 1, 1) * out
    else:
        q = out * scaler["std"][TARGET_INDEX] + scaler["mean"][TARGET_INDEX]
    return torch.sort(q, dim=-1).values


def training_target(y_scaled, last_pm, pm_scale, scaler, window_scale):
    """Target in the same units as the network output. For window_scale: (y_raw - last_pm) / pm_scale.
    Dividing by a positive number keeps quantiles valid: the q-quantile of (Y-a)/s is (Q_q(Y)-a)/s."""
    if not window_scale:
        return y_scaled
    y_raw = y_scaled * scaler["std"][TARGET_INDEX] + scaler["mean"][TARGET_INDEX]
    return (y_raw - last_pm.view(-1, 1)) / pm_scale.view(-1, 1)


def future_noise_std(out_len, noise):
    """Std of the simulated forecast error at lead hour h = noise * h / out_len (scaled units):
    almost nothing for hour 1, largest for hour 24 - real weather forecasts get worse with lead time."""
    return noise * np.arange(1, out_len + 1, dtype="float32") / out_len


def add_future_noise_torch(xf, noise):
    """TRAINING ONLY: Gaussian noise on the scaled future block (B, H, Ff), so the model learns not to
    trust the 'perfect' ERA5 future blindly. Uses torch's global RNG -> reproducible with set_seed."""
    if noise <= 0:
        return xf
    std = torch.from_numpy(future_noise_std(xf.shape[1], noise)).to(xf.device).view(1, -1, 1)
    return xf + torch.randn_like(xf) * std


def add_future_noise_numpy(xf, noise, seed=123):
    """EVALUATION: same noise profile with a fixed seed, so a 'noisy forecast' score is reproducible."""
    if noise <= 0:
        return xf
    rng = np.random.default_rng(seed)
    std = future_noise_std(xf.shape[1], noise).reshape(1, -1, 1)
    return (xf + rng.standard_normal(xf.shape).astype("float32") * std).astype("float32")
