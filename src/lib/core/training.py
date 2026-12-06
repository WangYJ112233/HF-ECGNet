"""Components shared by network training and inference: EMA weight averaging, and ensemble inference over a set of state_dicts."""
from __future__ import annotations

import numpy as np
import torch

import config_ef as V3
from lib.model_definitions import HFECGNet


class EMA:
    """Decay d_t = min(0.999, (1+t)/(10+t)); parameters and buffers (BatchNorm statistics) are averaged together; integer buffers are copied directly.
    residual = ∏ d_t, i.e. the fraction of the initial weights that remains in the EMA."""

    def __init__(self, model):
        state = model.state_dict()
        self.keys = list(state)
        self.live_f = [state[k] for k in self.keys if state[k].dtype.is_floating_point]
        self.live_i = [state[k] for k in self.keys if not state[k].dtype.is_floating_point]
        self.shadow_f = [v.detach().clone().float() for v in self.live_f]
        self.shadow_i = [v.detach().clone() for v in self.live_i]
        self.t, self.residual = 0, 1.0

    @torch.no_grad()
    def update(self):
        d = min(0.999, (1 + self.t) / (10 + self.t))
        self.t += 1
        self.residual *= d
        torch._foreach_mul_(self.shadow_f, d)
        torch._foreach_add_(self.shadow_f, [v.float() for v in self.live_f], alpha=1 - d)
        for s, v in zip(self.shadow_i, self.live_i):
            s.copy_(v)

    def state_dict(self, model) -> dict:
        names_f = [k for k in self.keys if model.state_dict()[k].dtype.is_floating_point]
        names_i = [k for k in self.keys if not model.state_dict()[k].dtype.is_floating_point]
        out = dict(zip(names_f, [v.detach().cpu().clone() for v in self.shadow_f]))
        out.update(zip(names_i, [v.detach().cpu().clone() for v in self.shadow_i]))
        return {k: out[k] for k in self.keys}


@torch.no_grad()
def predict(states, array, rows, device, batch: int = 256) -> np.ndarray:
    """states: list of state_dicts. Returns (n, len(states)) probabilities."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.zeros((len(rows), len(states)), dtype=np.float64)
    order = np.argsort(rows)
    models = []
    for s in states:
        m = HFECGNet(dropout=V3.RECIPE["dropout"])
        m.load_state_dict(s, strict=True)
        models.append(m.to(device).eval())
    for start in range(0, len(rows), batch):
        sel = order[start:start + batch]
        x = torch.from_numpy(np.clip(np.asarray(array[rows[sel]], dtype=np.float32), -12, 12)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            for j, m in enumerate(models):
                out[sel, j] = torch.sigmoid(m(x).float()).cpu().numpy()
    return out
