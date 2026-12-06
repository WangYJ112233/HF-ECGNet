#!/usr/bin/env python3
"""Step 39. Variational autoencoder of median beats and typical beats along the HF-ECGNet-EF output (Figure 4C).

1. β-VAE: trained on the 12-lead median beats (step 38, [12,400], z-scores) of training-set patients (training pool, ±7 days), without any labels.
   Convolutional encoder → 24 latent factors → transposed-convolution decoder; loss = reconstruction MSE + β·KL. β is the largest value in
   {4e-3, 1e-3, 2.5e-4} with "median per-ECG reconstruction correlation of validation-set beats ≥0.98" (reconstruction quality only, labels not consulted).
2. Direction: on the training-set out-of-fold rows, the latent factors are regressed on the out-of-fold logit of HF-ECGNet-EF (conditional mean line
   of z: z(l) = z̄ + cov(z,l)/var(l)·(l − l̄)); decoding at the 5th, 25th, 50th, 75th and 95th percentiles of the out-of-fold logit gives
   5 "typical beats"; the proportion of logit variance linearly explained by the latent factors is also reported.
3. Checks (feeding beats back into the network):
   - Fidelity: each ECG of the MIMIC-Inpatient test set is replaced by its own median beat tiled to 10 s at its own heart rate; correlation of
     the HF-ECGNet-EF output with the output for the original ECG, and AUROC; repeated with the VAE-reconstructed beat.
   - Morphing: network output for the 5 typical beats (heart rate 75/min) tiled to 10 s.
   - Segment swap: network output after the P wave, the QRS complex or the ST-T segment of the high-score beat is swapped into the low-score beat.
out: outputs/3_ef/39_beat_autoencoder/{vae.pt, latents_*.npy, summary.json}; figures/data/{morph_beats,morph_checks}.csv (aggregates only)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
import config as C  # noqa: E402
from lib.core.stats import auc  # noqa: E402
from hflib import select as SEL  # noqa: E402
from hflib.common import wait_gpu_free, write_json  # noqa: E402
from hflib.train import predict  # noqa: E402

S38 = V3.V3 / "38_median_beats"
OUT = V3.V3 / "39_beat_autoencoder"
FIG = C.ROOT / "figures" / "data"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LATENT, EPOCHS, BATCH, SEED = 24, 30, 512, 20260806
BETAS = (4e-3, 1e-3, 2.5e-4)
RECON_MIN = 0.98
LEVELS = (5, 25, 50, 75, 95)
R0 = 150                                      # position of the R peak in the median beat (which starts at −300 ms)
SEG = {"P wave": (-250, -60), "QRS complex": (-60, 70), "ST-T segment": (70, 420)}   # relative to the R peak, ms


class VAE(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        ch = (12, 64, 128, 256, 256)
        enc = []
        for a, b, k in zip(ch[:-1], ch[1:], (7, 7, 5, 5)):
            enc += [nn.Conv1d(a, b, k, 2, k // 2), nn.BatchNorm1d(b), nn.GELU()]
        self.enc = nn.Sequential(*enc)
        self.mu, self.lv = nn.Linear(256 * 25, latent), nn.Linear(256 * 25, latent)
        self.up = nn.Linear(latent, 256 * 25)
        dec = []
        for a, b in ((256, 256), (256, 128), (128, 64), (64, 32)):
            dec += [nn.ConvTranspose1d(a, b, 4, 2, 1), nn.BatchNorm1d(b), nn.GELU()]
        self.dec = nn.Sequential(*dec, nn.Conv1d(32, 12, 7, 1, 3))

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.mu(h), self.lv(h)

    def decode(self, z):
        return self.dec(self.up(z).view(-1, 256, 25))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(.5 * lv)
        return self.decode(z), mu, lv


def train_vae(x: torch.Tensor, beta: float, device) -> VAE:
    torch.manual_seed(SEED)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    m = VAE().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = EPOCHS * (len(x) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=.05)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(x), generator=g)
        tot = 0.0
        for i in range(len(x) // BATCH):
            b = x[perm[i * BATCH:(i + 1) * BATCH]].to(device).float()
            rec, mu, lv = m(b)
            mse = F.mse_loss(rec, b)
            kl = (-.5 * (1 + lv - mu.pow(2) - lv.exp())).mean()
            loss = mse + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(mse)
        if ep in (0, EPOCHS - 1) or (ep + 1) % 10 == 0:
            print(f"  beta {beta:g} epoch {ep + 1} mse {tot / (len(x) // BATCH):.4f}", flush=True)
    return m.eval()


@torch.no_grad()
def encode(m, x, device):
    return np.concatenate([m.encode(torch.from_numpy(np.asarray(x[i:i + 4096], dtype=np.float32)).to(device))[0].cpu().numpy() for i in range(0, len(x), 4096)])


@torch.no_grad()
def decode(m, z, device):
    return np.concatenate([m.decode(torch.from_numpy(np.asarray(z[i:i + 4096], dtype=np.float32)).to(device)).cpu().numpy() for i in range(0, len(z), 4096)])


def recon_corr(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def tile(beats: np.ndarray, rr_ms: np.ndarray) -> np.ndarray:
    """Tiles median beats to 10 s at the given RR ([n,12,5000]) with a 20 ms linear transition at the seams, then z-scores each lead (as in the model input)."""
    out = np.zeros((len(beats), 12, 5000), dtype=np.float32)
    for i, (b, rr) in enumerate(zip(beats, rr_ms)):
        p = int(np.clip(round((rr if np.isfinite(rr) else 800.0) / 2), 150, 1000))
        a = int(round(.375 * p))
        idx = np.clip(np.arange(R0 - a, R0 - a + p), 0, b.shape[1] - 1)      # samples beyond the window take the edge value (baseline)
        cyc = b[:, idx].astype(np.float32).copy()
        k = min(10, p // 4)
        w = np.linspace(0, 1, k, dtype=np.float32)
        cyc[:, :k] = w * cyc[:, :k] + (1 - w) * cyc[:, -1:]                  # seam transition
        rec = np.tile(cyc, (1, 5000 // p + 2))[:, :5000]
        mu, sd = rec.mean(1, keepdims=True), rec.std(1, keepdims=True)
        out[i] = np.clip((rec - mu) / np.where(sd > 1e-6, sd, 1.0), -12, 12)
    return out


def oof_logit(cfg) -> pd.DataFrame:
    parts = [pd.read_csv(SEL.job_dir(cfg, s, f) / "oof.csv.gz", usecols=["subject_id", "p"]) for s in (1, 2) for f in range(V3.N_FOLDS)]
    o = pd.concat(parts).groupby("subject_id", as_index=False).p.mean()
    o["logit"] = np.log(np.clip(o.p, 1e-6, 1 - 1e-6) / (1 - np.clip(o.p, 1e-6, 1 - 1e-6)))
    return o


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wait_gpu_free()
    device = torch.device("cuda")
    beats = np.load(S38 / "mimic.npy", mmap_mode="r")
    idx = pd.read_csv(S38 / "mimic_index.csv.gz")
    idx["path"] = idx.path.astype(str)
    ev = pd.read_csv(V3.S13 / "index_eval_ids.csv.gz", usecols=["subject_id", "ecg_path", "split"]).rename(columns={"ecg_path": "path"})
    fu = pd.read_csv(V3.S13 / "hf_followup_eval_ids.csv.gz", usecols=["subject_id", "path", "split"])
    held = set(ev.path.astype(str)) | set(fu.path.astype(str))
    ok = idx.n_beats.ge(3)
    tr_rows = idx[ok & ~idx.path.isin(held)].beat_row.to_numpy()
    va_rows = idx[ok & idx.path.isin(set(ev[ev.split.eq("validation")].path.astype(str)))].beat_row.to_numpy()
    x_tr = torch.from_numpy(np.asarray(beats[np.sort(tr_rows)], dtype=np.float16))
    x_va = np.asarray(beats[np.sort(va_rows)], dtype=np.float32)
    summary = {"train_beats": int(len(tr_rows)), "validation_beats": int(len(va_rows)), "latent": LATENT, "betas": {}}
    chosen = None
    for beta in BETAS:                                                   # from largest to smallest: take the largest β that meets the reconstruction criterion
        m = train_vae(x_tr, beta, device)
        r = recon_corr(x_va, decode(m, encode(m, x_va, device), device))
        summary["betas"][str(beta)] = {"validation_recon_r_median": float(np.median(r)), "q10": float(np.quantile(r, .1))}
        print("beta", beta, summary["betas"][str(beta)], flush=True)
        if np.median(r) >= RECON_MIN or beta == BETAS[-1]:
            chosen = (beta, m)
            break
    beta, m = chosen
    summary["beta"] = beta
    torch.save({"state_dict": m.state_dict(), "beta": beta, "latent": LATENT}, OUT / "vae.pt")

    # ---- latents of every set
    lat = {"mimic": encode(m, beats, device)}
    for s in ("echonext_test", "echonext_train", "echonext_val"):
        lat[s] = encode(m, np.load(S38 / f"{s}.npy", mmap_mode="r"), device)
    for s, z in lat.items():
        np.save(OUT / f"latents_{s}.npy", z.astype(np.float32))

    # ---- direction on training OOF rows
    dec = json.loads((V3.S17 / "decisions_ef.json").read_text())
    oof = pd.read_csv(V3.S13 / "oof_rows.csv.gz", usecols=["subject_id", "ecg_path"]).rename(columns={"ecg_path": "path"})
    oof["path"] = oof.path.astype(str)
    oof = oof.merge(oof_logit(dec["final"]), on="subject_id").merge(idx[ok][["path", "beat_row"]], on="path")
    z, l = lat["mimic"][oof.beat_row.to_numpy()], oof.logit.to_numpy()
    zc, lc = z - z.mean(0), l - l.mean()
    slope = (zc * lc[:, None]).mean(0) / lc.var()                         # slope of E[z | l]
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), l, rcond=None)
    r2 = 1 - ((l - np.column_stack([np.ones(len(z)), z]) @ coef) ** 2).sum() / (lc ** 2).sum()
    levels = np.percentile(l, LEVELS)
    zl = z.mean(0)[None, :] + (levels - l.mean())[:, None] * slope[None, :]
    morph = decode(m, zl, device)                                         # [5,12,400]
    summary["direction"] = {"oof_rows": int(len(oof)), "logit_r2_from_latents": float(r2), "levels_logit": levels.tolist(),
                            "levels_probability": (1 / (1 + np.exp(-levels))).tolist()}
    np.save(OUT / "morph_beats.npy", morph.astype(np.float32))
    t_ms = (np.arange(400) - R0) * 2
    rows = [{"level": f"P{p}", "probability": float(1 / (1 + np.exp(-lv))), "lead": LEADS[j], "time_ms": int(t), "value": float(v)}
            for p, lv, mb in zip(LEVELS, levels, morph) for j in range(12) for t, v in zip(t_ms, mb[j])]
    pd.DataFrame(rows).to_csv(FIG / "morph_beats.csv", index=False)

    # ---- checks through the network
    spec = json.loads((V3.S18 / "specification_ef.json").read_text())
    states = [torch.load(C.ROOT / p, map_location="cpu", weights_only=False)["state_dict"] for p in spec["members"]]
    score = lambda arr: predict(states, arr, np.arange(len(arr)), device)[0].mean(axis=1)  # noqa: E731
    checks = []
    # fidelity on the MIMIC-Inpatient test set
    ti = pd.read_csv(V3.S19 / "predictions" / "lvef_test_index.csv.gz", usecols=["subject_id", "label", "ecg_v3"])
    ti = ti[ti.label.notna()].merge(ev[ev.split.eq("test")], on="subject_id").assign(path=lambda d: d.path.astype(str)).merge(idx[ok], on="path")
    own = np.asarray(beats[ti.beat_row.to_numpy()], dtype=np.float32)
    rec = decode(m, lat["mimic"][ti.beat_row.to_numpy()], device)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    y = ti.label.astype(int).to_numpy()
    for name, b in (("median beat tiled at own heart rate", own), ("VAE reconstruction tiled at own heart rate", rec)):
        p = score(tile(b, ti.rr_ms.to_numpy()))
        checks.append({"check": "fidelity", "input": name, "n": len(ti), "auroc": auc(y, p), "auroc_full_ecg": auc(y, ti.ecg_v3.to_numpy()),
                       "pearson_logit": float(np.corrcoef(lg(p), lg(ti.ecg_v3.to_numpy()))[0, 1]), "probability": np.nan})
    # morph levels
    pm = score(tile(morph, np.full(len(morph), 800.0)))
    for p_, lv, v in zip(LEVELS, levels, pm):
        checks.append({"check": "morph", "input": f"P{p_}", "n": 1, "target_probability": float(1 / (1 + np.exp(-lv))), "probability": float(v)})
    # segment swaps: low-score beat with one segment taken from the high-score beat
    lo, hi = morph[0], morph[-1]
    hyb, names = [lo], ["low-score beat (P5)"]
    for sname, (a, b) in SEG.items():
        h = lo.copy()
        i0, i1 = R0 + a // 2, R0 + b // 2
        h[:, i0:i1] = hi[:, i0:i1]
        hyb.append(h)
        names.append(f"P5 + {sname} of P95")
    hyb.append(hi)
    names.append("high-score beat (P95)")
    ph = score(tile(np.stack(hyb), np.full(len(hyb), 800.0)))
    for n_, v in zip(names, ph):
        checks.append({"check": "segment swap", "input": n_, "n": 1, "probability": float(v)})
    pd.DataFrame(checks).to_csv(FIG / "morph_checks.csv", index=False)
    summary["checks"] = checks
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
