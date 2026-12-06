#!/usr/bin/env python3
"""HF-ECGNet definition and MIMIC-IV ECG decoder."""
# Reading notes
# Purpose: defines the HF-ECGNet network and the waveform reading functions reused by quality control, caching and inference.
# Input: the network takes standardized waveforms of shape [batch, 12 leads, 5000 samples]; the decoder takes a WFDB header file path.
# Output: the network returns one logit per ECG; the decoder returns a float32 array in standard lead order, in mV.
# Usage: this module does not start training; EF, 90-day and 365-day mortality use separate weights, and the three-seed ensemble is built in the training scripts.

from __future__ import annotations

import math
import os
import re
import sys
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import torch
import torch.nn as nn


# Input convention: standard 12-lead order; leads must be reordered before model inference, as the model cannot identify them by itself.
MODEL_LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GAIN_PATTERN = re.compile(r"^([+-]?[0-9]*\.?[0-9]+)(?:\(([+-]?[0-9]*\.?[0-9]+)\))?/([^\s]+)")
MIMIC_ECG_DATASET = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config import MIMIC_ECG_ZIP as DEFAULT_MIMIC_ECG_ZIP  # noqa: E402
MIMIC_ECG_ZIP_ENV = "HF_ECG_MIMIC_ECG_ZIP"


# Check whether the path contains the MIMIC ECG dataset directory name, which decides whether the project ZIP can be used automatically.
def _is_mimic_ecg_path(header_path: str | Path) -> bool:
    parts = PurePosixPath(str(header_path).replace("\\", "/")).parts
    return MIMIC_ECG_DATASET in parts


# Look for the ZIP by priority: explicit argument, environment variable, project default archive; return None when not configured and keep reading files.
def _resolve_mimic_ecg_zip(
    header_path: str | Path,
    zip_path: str | Path | None,
) -> Path | None:
    """Resolve an explicit, environment, or project-local MIMIC ECG archive."""
    # An explicitly passed ZIP takes priority; next the environment variable is read, and only then the default ZIP inside the current project is tried.
    configured = zip_path
    if configured is None:
        configured = os.environ.get(MIMIC_ECG_ZIP_ENV)
    if configured is None and DEFAULT_MIMIC_ECG_ZIP.is_file() and _is_mimic_ecg_path(header_path):
        configured = DEFAULT_MIMIC_ECG_ZIP
    if configured is None:
        return None
    resolved = Path(configured).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Configured MIMIC ECG ZIP does not exist: {resolved}")
    return resolved


# Cache the ZIP directory index; the process ID is part of the cache key so that a forked process does not reuse the file handle of its parent.
@lru_cache(maxsize=4)
def _open_mimic_ecg_zip(zip_path: str, process_id: int) -> zipfile.ZipFile:
    """Keep one ZIP central-directory index per archive and process."""
    del process_id  # Part of the cache key so forked workers do not share handles.
    return zipfile.ZipFile(zip_path, mode="r")


# Map a local header file path to the member path inside the ZIP; paths that include the dataset name or files are both accepted.
def _mimic_ecg_header_member(header_path: str | Path) -> PurePosixPath:
    normalized = PurePosixPath(str(header_path).replace("\\", "/"))
    parts = normalized.parts
    if MIMIC_ECG_DATASET in parts:
        start = parts.index(MIMIC_ECG_DATASET)
        return PurePosixPath(*parts[start:])
    if "files" in parts:
        start = parts.index("files")
        return PurePosixPath(MIMIC_ECG_DATASET, *parts[start:])
    raise ValueError(
        "Cannot map WFDB header path into the MIMIC ECG ZIP: "
        f"{header_path}"
    )


# SE channel attention: aggregate features over time, then produce a scaling weight for each feature channel; channels are not the original leads.
class SqueezeExcite1D(nn.Module):
    # Build temporal average pooling and two 1×1 convolutions; the hidden dimension is at least 8, and Sigmoid keeps the weights within 0–1.
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    # [B,C,T] → weights [B,C,1]; broadcast multiplication keeps the original feature shape.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


# 1D inverted residual block: channel expansion → depthwise temporal convolution → SE → channel projection; a residual is added when shapes match.
class MBConv1D(nn.Module):
    # expand sets the number of hidden channels, kernel the temporal window, stride the downsampling; drop is used only on the residual branch.
    def __init__(self, in_channels: int, out_channels: int, expand: int, kernel: int, stride: int, drop: float):
        super().__init__()
        # The expansion stage mixes feature channels with a 1×1 convolution; the depthwise convolution that follows processes each channel along time only.
        hidden = in_channels * expand
        layers: list[nn.Module] = []
        if expand != 1:
            layers.extend([
                nn.Conv1d(in_channels, hidden, 1, bias=False),
                nn.BatchNorm1d(hidden),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            # groups=hidden means depthwise convolution; an odd kernel with kernel//2 padding keeps the length unchanged when stride=1.
            nn.Conv1d(hidden, hidden, kernel, stride=stride, padding=kernel // 2, groups=hidden, bias=False),
            nn.BatchNorm1d(hidden),
            nn.SiLU(inplace=True),
            SqueezeExcite1D(hidden),
            nn.Conv1d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
        ])
        self.block = nn.Sequential(*layers)
        # The residual addition requires identical shapes on both sides; the Dropout here is ordinary element-wise dropout, not stochastic depth.
        self.residual = stride == 1 and in_channels == out_channels
        self.dropout = nn.Dropout(drop) if drop > 0 else nn.Identity()

    # Compute the convolution branch first; add the input only when the stride is 1 and the input and output channels are equal.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + self.dropout(out) if self.residual else out


# The convolutional backbone and the Transformer share the feature sequence; the average-pooled and CLS representations are concatenated for binary classification.
class HFECGNet(nn.Module):
    """EfficientNet1D + Transformer architecture shared by the HF-ECGNet models."""

    # Build 13 MBConv blocks, a 3-layer 6-head Transformer and a 384→192→1 classification head (default d_model=192).
    def __init__(self, dropout: float = 0.25, d_model: int = 192):
        super().__init__()
        # Default shapes: [B,12,5000] → [B,32,2500]; the first layer already processes all original leads jointly.
        self.stem = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )
        # Each tuple is (expansion ratio, temporal kernel size, stride of the first block, output channels, repeats).
        # The temporal lengths of the six stages are 2500, 1250, 625, 313, 157 and 157, with 13 blocks in total.
        settings = [
            (1, 3, 1, 32, 1),
            (4, 5, 2, 48, 2),
            (4, 5, 2, 64, 2),
            (4, 3, 2, 96, 3),
            (6, 5, 2, 160, 3),
            (6, 3, 1, 192, 2),
        ]
        blocks: list[nn.Module] = []
        in_channels = 32
        total = sum(item[-1] for item in settings)
        block_index = 0
        for expand, kernel, stride, out_channels, repeats in settings:
            for repeat in range(repeats):
                blocks.append(MBConv1D(
                    in_channels,
                    out_channels,
                    expand,
                    kernel,
                    # Only the first block of a stage downsamples; the following repeated blocks have a fixed stride of 1.
                    stride if repeat == 0 else 1,
                    drop=0.10 * block_index / max(total - 1, 1),
                ))
                in_channels = out_channels
                block_index += 1
        self.efficientnet = nn.Sequential(*blocks)
        # By default the backbone output [B,192,157] is projected to d_model channels, shared by the two summary branches.
        self.local_projection = nn.Sequential(
            nn.Conv1d(in_channels, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # 321 is the reserved capacity of the learnable position vectors; the standard input yields only 157 time tokens plus 1 CLS.
        self.position = nn.Parameter(torch.zeros(1, 321, d_model))
        # By default each head has 192/6=32 dimensions and the feed-forward width is 768; norm_first=True means Pre-LN.
        # The default dropout of this class is 0.25; training passes 0.35 (config_ef.RECIPE).
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=6,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        # The convolutional average representation and the Transformer CLS each have d_model dimensions; after concatenation a two-layer MLP outputs one logit.
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)

    # The forward pass returns logits of shape [B]; training uses BCEWithLogitsLoss, and the caller applies Sigmoid at prediction time.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The shapes below assume the standard 10 s, 500 Hz input and d_model=192: the backbone and projection output [B,192,157].
        local_sequence = self.local_projection(self.efficientnet(self.stem(x)))
        # Branch 1: average pooling over time, keeping the global convolutional features [B,192].
        local_embedding = local_sequence.mean(dim=2)
        # Branch 2: convert to the [B,157,192] layout required by a batch_first Transformer; tokens are ordered in time.
        tokens = local_sequence.transpose(1, 2)
        # All ECGs share the same learnable CLS parameter; with CLS added the shape is [B,158,192].
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        if tokens.size(1) > self.position.size(1):
            raise ValueError(f"Token sequence {tokens.size(1)} exceeds positional capacity {self.position.size(1)}")
        tokens = tokens + self.position[:, :tokens.size(1)]
        # Only token 0 of the Transformer output is taken as the whole-sequence representation; after LayerNorm it is [B,192].
        temporal_embedding = self.norm(self.transformer(tokens)[:, 0])
        # Concatenation gives [B,384], the classification head outputs [B,1], and only the last singleton dimension is squeezed to give [B].
        return self.head(torch.cat([local_embedding, temporal_embedding], dim=1)).squeeze(1)


# Parse the WFDB gain, optional baseline and voltage unit; return the gain, the baseline and the multiplier that converts to mV.
def parse_gain_baseline_unit(gain_field: str, adc_zero: float) -> tuple[float, float, float]:
    match = GAIN_PATTERN.match(str(gain_field))
    if not match:
        raise ValueError(f"Cannot parse WFDB gain field: {gain_field!r}")
    gain = float(match.group(1))
    baseline = float(match.group(2)) if match.group(2) is not None else float(adc_zero)
    unit = match.group(3).lower().replace("µ", "u")
    # WFDB supports mV, µV/uV and V; decoding converts everything to mV, and the physical amplitude keeps its meaning only until standardization.
    multipliers = {"mv": 1.0, "uv": 1e-3, "v": 1e3}
    if unit not in multipliers:
        raise ValueError(f"Unsupported WFDB voltage unit: {unit!r}")
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError(f"Invalid WFDB gain: {gain}")
    return gain, baseline, multipliers[unit]


# Read a format-16 waveform from a plain file or from the ZIP, check leads and sampling rate, convert to mV and unify the length.
def read_wfdb_fmt16_millivolts(
    header_path: str | Path,
    target_samples: int = 5000,
    zip_path: str | Path | None = None,
) -> np.ndarray:
    """Decode one MIMIC-IV ECG record from files or ZIP to shape [12, 5000]."""
    header_path = Path(header_path)
    archive_path = _resolve_mimic_ecg_zip(header_path, zip_path)
    archive = None
    header_member = None
    if archive_path is None:
        header_text = header_path.read_text(encoding="utf-8")
    else:
        archive = _open_mimic_ecg_zip(str(archive_path), os.getpid())
        header_member = _mimic_ecg_header_member(header_path)
        try:
            header_text = archive.read(str(header_member)).decode("utf-8")
        except KeyError as error:
            raise FileNotFoundError(
                f"WFDB header is absent from {archive_path}: {header_member}"
            ) from error
    lines = [
        line.strip() for line in header_text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        raise ValueError(f"Empty WFDB header: {header_path}")
    first = lines[0].split()
    if len(first) < 4:
        raise ValueError(f"Malformed WFDB record line: {header_path}")
    n_signals, sampling_rate, sample_count = int(first[1]), float(first[2].split("/")[0]), int(first[3])
    # Only 12 leads at 500 Hz are accepted; any other sampling rate is rejected outright, with no implicit resampling in the decoder.
    if n_signals != 12 or sampling_rate != 500.0:
        raise ValueError(f"Expected 12 leads at 500 Hz, got {n_signals} at {sampling_rate} in {header_path}")

    dat_names: set[str] = set()
    gains, baselines, multipliers, leads = [], [], [], []
    for line in lines[1:1 + n_signals]:
        parts = line.split()
        if len(parts) < 9:
            raise ValueError(f"Malformed signal line in {header_path}: {line}")
        fmt = parts[1].split("x")[0].split(":")[0].split("+")[0]
        if fmt != "16":
            raise ValueError(f"Only WFDB format 16 is supported, got {parts[1]!r}")
        dat_names.add(parts[0])
        gain, baseline, multiplier = parse_gain_baseline_unit(parts[2], float(parts[4]))
        gains.append(gain); baselines.append(baseline); multipliers.append(multiplier); leads.append(parts[-1])
    if len(dat_names) != 1 or len(set(leads)) != 12 or set(leads) != set(MODEL_LEAD_ORDER):
        raise ValueError(f"Missing, duplicated, or unexpected leads in {header_path}: {leads}")

    dat_name = next(iter(dat_names))
    if archive is None:
        dat_source = str(header_path.with_name(dat_name))
        raw = np.fromfile(dat_source, dtype="<i2")
    else:
        assert archive_path is not None and header_member is not None
        dat_member = header_member.parent / dat_name
        dat_source = f"{archive_path}!/{dat_member}"
        try:
            raw = np.frombuffer(archive.read(str(dat_member)), dtype="<i2")
        except KeyError as error:
            raise FileNotFoundError(
                f"WFDB signal is absent from {archive_path}: {dat_member}"
            ) from error
    # Format 16 is decoded as little-endian int16; the raw bytes are stored interleaved as [sample, lead].
    expected = sample_count * n_signals
    if raw.size < expected:
        raise ValueError(f"Truncated WFDB file {dat_source}: {raw.size} < {expected}")
    raw = raw[:expected].reshape(sample_count, n_signals).astype("float32")
    # Physical voltage (mV) = (ADC value − baseline) / gain × unit multiplier.
    physical = (
        (raw - np.asarray(baselines, dtype="float32")[None, :])
        / np.asarray(gains, dtype="float32")[None, :]
    ) * np.asarray(multipliers, dtype="float32")[None, :]
    # Reorder by the lead names in the header rather than by storage index; the output axis order becomes [lead, sample].
    lookup = {lead: index for index, lead in enumerate(leads)}
    ordered = np.stack([physical[:, lookup[lead]] for lead in MODEL_LEAD_ORDER], axis=0)
    # Length handling at the decoding level: short records are zero-padded at the end, long records keep the central segment; later waveform QC still applies.
    if sample_count < target_samples:
        ordered = np.pad(ordered, ((0, 0), (0, target_samples - sample_count)))
    elif sample_count > target_samples:
        start = (sample_count - target_samples) // 2
        ordered = ordered[:, start:start + target_samples]
    if ordered.shape != (12, target_samples) or not np.isfinite(ordered).all():
        raise ValueError(f"Invalid decoded waveform from {header_path}: {ordered.shape}")
    return ordered.astype("float32", copy=False)


# Per-lead z-score of a single [12,5000] waveform, clipped to [-12,12]; the output is no longer in mV.
def standardize_per_lead(waveform_mv: np.ndarray) -> np.ndarray:
    """Z-score each lead within each ECG, then clip to [-12, 12]."""
    x = np.asarray(waveform_mv, dtype="float32")
    if x.shape != (12, 5000):
        raise ValueError(f"Expected (12, 5000), got {x.shape}")
    mean = x.mean(axis=1, keepdims=True)
    # The population standard deviation is computed independently for each lead of each record; the lower bound 1e-6 prevents division by zero on flat leads.
    std = x.std(axis=1, keepdims=True)
    x = (x - mean) / np.maximum(std, np.float32(1e-6))
    return np.clip(x, -12.0, 12.0).astype("float32", copy=False)
