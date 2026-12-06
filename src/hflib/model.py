"""HFECGNetV3: adds two optional components to the backbone and classification head of lib.model_definitions.HFECGNet.

- reg_head (interval-censored regression): 384→192→1, outputs the mean μ of the standardized LVEF; log_sigma is a global learnable parameter.
- decoder (masked-reconstruction pretraining): each Transformer output token (192 dimensions, after the shared LayerNorm) is linearly mapped to
  12 leads × 32 samples; the 157 tokens are concatenated into 5,024 points and the first 5,000 are kept (the total stride of the backbone is 32).
Without these two components, the state_dict has exactly the same structure as that of HFECGNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import config_ef as V3
from lib.model_definitions import HFECGNet

ENCODER_PREFIXES = ("stem.", "efficientnet.", "local_projection.", "cls_token", "position", "transformer.", "norm.")


class HFECGNetV3(HFECGNet):
    def __init__(self, dropout: float = 0.35, reg: bool = False, mae: bool = False, d_model: int = 192):
        super().__init__(dropout=dropout, d_model=d_model)
        self.has_reg, self.has_mae = reg, mae
        if reg:
            self.reg_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, d_model), nn.SiLU(inplace=True),
                                          nn.Dropout(dropout), nn.Linear(d_model, 1))
            self.log_sigma = nn.Parameter(torch.zeros(()))
        if mae:
            self.decoder = nn.Linear(d_model, 12 * V3.PRETRAIN["token_samples"])

    def encode(self, x: torch.Tensor):
        local_sequence = self.local_projection(self.efficientnet(self.stem(x)))
        local_embedding = local_sequence.mean(dim=2)
        tokens = local_sequence.transpose(1, 2)
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.position[:, :tokens.size(1) + 1]
        out = self.transformer(tokens)
        return local_embedding, out

    def forward_all(self, x: torch.Tensor):
        local_embedding, out = self.encode(x)
        z = torch.cat([local_embedding, self.norm(out[:, 0])], dim=1)
        logit = self.head(z).squeeze(1)
        mu = self.reg_head(z).squeeze(1) if self.has_reg else None
        return logit, mu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[0]

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        _, out = self.encode(x)
        tok = self.decoder(self.norm(out[:, 1:]))                       # [B, 157, 12*32]
        b, n, _ = tok.shape
        s = V3.PRETRAIN["token_samples"]
        rec = tok.view(b, n, 12, s).permute(0, 2, 1, 3).reshape(b, 12, n * s)
        return rec[:, :, :x.shape[-1]]


def encoder_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if k.startswith(ENCODER_PREFIXES)}


def build_from_state(state: dict, dropout: float) -> HFECGNetV3:
    m = HFECGNetV3(dropout=dropout, reg=any(k.startswith("reg_head.") for k in state), mae=any(k.startswith("decoder.") for k in state))
    m.load_state_dict(state, strict=True)
    return m
