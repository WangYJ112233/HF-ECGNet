"""HF-ECGNet-EF training: sampling of several ECGs per patient per epoch, interval-censored regression loss, initialization from the pretrained encoder,
and masked-reconstruction pretraining.

Recipe in config_ef.RECIPE (same as HF-ECGNet-Mort): AdamW, 1 epoch of linear warm-up then cosine annealing to 0, fp16, gradient clipping 1.0,
EMA weights as the final model, no early stopping, no epoch selection by any validation metric; no signature has any validation data argument.
Data augmentation is the GPU augmentation of lib.core.data.augment (the "v2" mode).
"""
from __future__ import annotations

import math
import time
import zlib

import numpy as np
import torch
import torch.nn as nn

import config_ef as V3
from lib.core.data import augment, loader
from lib.core.training import EMA
from hflib.model import HFECGNetV3, build_from_state, encoder_state

BATCH = V3.BATCH
LOG2PI = math.log(2 * math.pi)


def run_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) + V3.TORCH_SEED_BASE


def _setup(seed: int):
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


# ---------------------------------------------------------------- sampling
def multi_batches(ptr: np.ndarray, rows: np.ndarray, labels: np.ndarray, epochs: int, k: int, batch: int, rng: np.random.Generator):
    """In each epoch every patient gives min(n, k) ECGs drawn without replacement (with k=1 this has the same distribution as "one uniformly drawn ECG per patient
    per epoch" in lib.core.data.patient_batches); all are shuffled and cut into batches, and the incomplete last batch is dropped.
    labels: [n, c] float32 aligned with rows. Returns (batch row indices, batch labels, steps per epoch)."""
    counts = np.diff(ptr)
    owner = np.repeat(np.arange(len(counts)), counts)
    out_rows, out_y, steps = [], [], []
    for _ in range(epochs):
        key = rng.random(len(rows))
        order = np.lexsort((key, owner))                          # Random order within each patient
        rank = np.arange(len(rows)) - np.repeat(ptr[:-1], counts)  # Rank within the patient after sorting
        chosen = order[rank < k]
        chosen = chosen[rng.permutation(len(chosen))]
        n_b = len(chosen) // batch
        steps.append(n_b)
        for b in range(n_b):
            sel = chosen[b * batch:(b + 1) * batch]
            out_rows.append(rows[sel])
            out_y.append(labels[sel].astype(np.float32))
    return out_rows, out_y, steps[0]


def csr(groups: np.ndarray, values: np.ndarray, labels: np.ndarray):
    order = np.argsort(groups, kind="stable")
    g = groups[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ptr = np.r_[starts, len(g)].astype(np.int64)
    return ptr, np.asarray(values)[order], np.asarray(labels)[order], g[starts]


# ---------------------------------------------------------------- interval-censored Gaussian NLL
def log_interval_prob(lo: torch.Tensor, hi: torch.Tensor, lo_inf: torch.Tensor, hi_inf: torch.Tensor) -> torch.Tensor:
    """log(Φ(hi) − Φ(lo)). lo_inf / hi_inf mark the −∞ / +∞ endpoints; the inputs at these positions have already been replaced by finite values,
    so the value and gradient of every branch (including the branches not selected by torch.where) are finite. When both sides are finite,
    the upper tail is sign-flipped for numerical stability."""
    flip = lo > 0
    a = torch.where(flip, -hi, lo)
    b = torch.where(flip, -lo, hi)
    lb, la = torch.special.log_ndtr(b), torch.special.log_ndtr(a)
    two_sided = lb + torch.log1p(-torch.exp(torch.clamp(la - lb, max=-1e-6)))
    left = torch.special.log_ndtr(hi)        # (−∞, hi]
    right = torch.special.log_ndtr(-lo)      # [lo, +∞)
    return torch.where(lo_inf, left, torch.where(hi_inf, right, two_sided))


def interval_nll(mu: torch.Tensor, log_sigma: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Negative log of the interval-censored normal likelihood (mean). ±∞ endpoints are replaced by 0 before standardization (placeholders only;
    they do not enter the selected branch), so that the infinite gradient of (±∞ − μ)/σ with respect to σ does not become NaN in torch.where."""
    lo_inf, hi_inf = torch.isneginf(lo), torch.isposinf(hi)
    lo_f = torch.where(lo_inf, torch.zeros_like(lo), lo)
    hi_f = torch.where(hi_inf, torch.zeros_like(hi), hi)
    s = torch.exp(log_sigma)
    return -log_interval_prob((lo_f - mu) / s, (hi_f - mu) / s, lo_inf, hi_inf).mean()


# ---------------------------------------------------------------- supervised training
def train_v3(array, ptr, rows, labels, epochs: int, k: int, reg: bool, seed: int, device, init_state: dict | None = None, workers: int = 6):
    """labels: [n,3] = (binary label config_ef.LABEL, lo, hi), where lo/hi are the standardized LVEF interval. Returns (EMA state_dict, history, metadata)."""
    _setup(seed)
    model = HFECGNetV3(dropout=V3.RECIPE["dropout"], reg=reg).to(device)
    if init_state is not None:
        missing, unexpected = model.load_state_dict(encoder_state(init_state), strict=False)
        if unexpected or any(m.startswith(("stem.", "efficientnet.", "transformer.")) for m in missing):
            raise RuntimeError("pretrained encoder does not match")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 2)
    batches, ys, per_epoch = multi_batches(ptr, rows, labels, epochs, k, BATCH, rng)
    total, warm = len(batches), per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=V3.RECIPE["lr"], weight_decay=V3.RECIPE["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    ema = EMA(model)
    history, losses, started, skipped = [], [], time.time(), 0
    model.train()
    for step, (x, yb) in enumerate(loader(array, batches, ys, workers)):
        lr = V3.RECIPE["lr"] * ((step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        x = augment(x.to(device, non_blocking=True).to(torch.float32), gen, "v2")
        yb = yb.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logit, mu = model.forward_all(x)
            loss = bce(logit, yb[:, 0])
        if reg:
            loss = loss + V3.REG_LAMBDA * interval_nll(mu.float(), model.log_sigma.float(), yb[:, 1], yb[:, 2])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), V3.RECIPE["grad_clip"])
        skipped += int(not torch.isfinite(gnorm))
        scaler.step(opt)
        scaler.update()
        ema.update()
        losses.append(float(loss.detach()))
        if step + 1 == 200 and skipped > 20:
            raise RuntimeError(f"{skipped} of the first 200 optimizer steps had non-finite gradients")
        if (step + 1) % per_epoch == 0 or step + 1 == total:
            history.append({"step": step + 1, "train_loss": float(np.mean(losses)), "lr_end": lr, "seconds": round(time.time() - started, 1)})
            losses = []
    meta = {"steps": total, "steps_first_epoch": per_epoch, "patients": len(ptr) - 1, "ecg_passes": total * BATCH,
            "ema_residual_initial_weight": ema.residual, "skipped_steps_nonfinite_grad": skipped, "seconds": round(time.time() - started, 1)}
    if skipped > 0.01 * total:
        raise RuntimeError(f"{skipped} of {total} optimizer steps had non-finite gradients")
    if ema.residual >= 0.01:
        raise RuntimeError(f"EMA keeps {ema.residual:.3f} of the initial weights")
    return ema.state_dict(model), history, meta


@torch.no_grad()
def predict(states, array, rows, device, batch: int = 256):
    """Returns (probabilities [n, m], μ [n, m] or None)."""
    rows = np.asarray(rows, dtype=np.int64)
    models = [build_from_state(s, V3.RECIPE["dropout"]).to(device).eval() for s in states]
    reg = all(m.has_reg for m in models)
    p = np.zeros((len(rows), len(models)))
    mu = np.zeros((len(rows), len(models))) if reg else None
    order = np.argsort(rows)
    for start in range(0, len(rows), batch):
        sel = order[start:start + batch]
        x = torch.from_numpy(np.clip(np.asarray(array[rows[sel]], dtype=np.float32), -12, 12)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            for j, m in enumerate(models):
                logit, u = m.forward_all(x)
                p[sel, j] = torch.sigmoid(logit.float()).cpu().numpy()
                if reg:
                    mu[sel, j] = u.float().cpu().numpy()
    return p, mu


# ---------------------------------------------------------------- masked-reconstruction pretraining
def span_mask(b: int, n: int, device, gen: torch.Generator) -> torch.Tensor:
    """[b, n] boolean mask: on a grid of segments of length span with a random offset per ECG, a random half of the segments is masked; shared by the 12 leads."""
    span = V3.PRETRAIN["span"]
    offset = torch.randint(0, span, (b, 1), device=device, generator=gen)
    block = (torch.arange(n, device=device)[None, :] + offset) // span      # [b, n]
    n_blocks = int((n + span - 1) // span) + 1
    pick = torch.rand(b, n_blocks, device=device, generator=gen).argsort(dim=1) < int(round(V3.PRETRAIN["mask_ratio"] * n_blocks))
    return torch.gather(pick, 1, block)


def pretrain(array, rows: np.ndarray, monitor_rows: np.ndarray, seed: int, device, workers: int = 6, log=print):
    """rows: pretraining row indices (each row once per epoch). Returns (EMA state_dict, history, metadata)."""
    _setup(seed)
    model = HFECGNetV3(dropout=V3.RECIPE["dropout"], mae=True).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1)
    rng = np.random.default_rng(seed + 2)
    epochs = V3.PRETRAIN["epochs"]
    per_epoch = len(rows) // BATCH
    total, warm = per_epoch * epochs, per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=V3.RECIPE["lr"], weight_decay=V3.RECIPE["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    ema = EMA(model)
    history, started, step, skipped = [], time.time(), 0, 0
    for epoch in range(1, epochs + 1):
        perm = rows[rng.permutation(len(rows))[:per_epoch * BATCH]].reshape(per_epoch, BATCH)
        batches = list(perm)
        dummy = [np.zeros((BATCH, 1), np.float32)] * per_epoch
        model.train()
        losses = []
        for x, _ in loader(array, batches, dummy, workers):
            lr = V3.RECIPE["lr"] * ((step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1))))
            for g in opt.param_groups:
                g["lr"] = lr
            x = augment(x.to(device, non_blocking=True).to(torch.float32), gen, "v2")
            mask = span_mask(x.shape[0], x.shape[-1], device, gen)[:, None, :]
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                rec = model.reconstruct(x.masked_fill(mask, 0.0))
            err = (rec.float() - x) ** 2
            loss = (err * mask).sum() / (mask.sum() * x.shape[1]).clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), V3.RECIPE["grad_clip"])
            skipped += int(not torch.isfinite(gnorm))
            scaler.step(opt)
            scaler.update()
            ema.update()
            losses.append(float(loss.detach()))
            step += 1
            if step == 200 and skipped > 20:
                raise RuntimeError(f"{skipped} of the first 200 pretraining steps had non-finite gradients")
            if step % 2000 == 0:
                log(f"epoch {epoch} step {step}/{total} loss {np.mean(losses[-2000:]):.4f} {time.time() - started:.0f}s")
        mon = monitor_loss(ema.state_dict(model), array, monitor_rows, device, seed)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "monitor_loss_ema": mon, "seconds": round(time.time() - started, 1)})
        log(history[-1])
    if skipped > 0.01 * total:
        raise RuntimeError(f"{skipped} of {total} pretraining steps had non-finite gradients")
    meta = {"steps": total, "rows": len(rows), "monitor_rows": len(monitor_rows), "ema_residual_initial_weight": ema.residual,
            "skipped_steps_nonfinite_grad": skipped,
            "seconds": round(time.time() - started, 1)}
    return ema.state_dict(model), history, meta


@torch.no_grad()
def monitor_loss(state, array, rows, device, seed: int, batch: int = 256) -> float:
    """Reconstruction MSE under a fixed mask (fixed seed), recorded only."""
    m = build_from_state(state, V3.RECIPE["dropout"]).to(device).eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 99)
    tot, cnt = 0.0, 0.0
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    for s in range(0, len(rows), batch):
        x = torch.from_numpy(np.asarray(array[rows[s:s + batch]], dtype=np.float32)).to(device)
        mask = span_mask(x.shape[0], x.shape[-1], device, gen)[:, None, :]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            rec = m.reconstruct(x.masked_fill(mask, 0.0))
        tot += float((((rec.float() - x) ** 2) * mask).sum())
        cnt += float(mask.sum() * x.shape[1])
    return tot / max(cnt, 1.0)
