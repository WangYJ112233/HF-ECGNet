"""Data layer: decoding through a compact zip index, float16 memory-mapped cache, patient-level sampling batch source, GPU-side data augmentation.

Decoding uses read_wfdb_fmt16_millivolts and standardize_per_lead of lib.model_definitions; zip members are read through a prebuilt
"member → offset" index, so that each decoding process does not build its own ZipFile directory of 1.6 million members (about 1.5 GB of memory per process).
"""
from __future__ import annotations

import struct
import zipfile
import zlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import config as C
import config_core as V
import lib.model_definitions as MD

T = C.N_SAMPLES


# ---------------------------------------------------------------- decoding
class CompactZip:
    def __init__(self, path, index: dict):
        self.f, self.index = open(path, "rb"), index

    def read(self, name: str) -> bytes:
        offset, size, method = self.index[name]
        self.f.seek(offset)
        header = self.f.read(30)
        n, m = struct.unpack("<HH", header[26:30])
        self.f.seek(offset + 30 + n + m)
        data = self.f.read(size)
        return zlib.decompress(data, -15) if method == zipfile.ZIP_DEFLATED else data


def member_index(keys) -> dict:
    """keys: path in record_list (without extension). Returns (offset, compressed size, method) of the .hea/.dat members."""
    wanted = set()
    for k in keys:
        wanted |= {f"{C.MIMIC_ECG_DATASET}/{k}.hea", f"{C.MIMIC_ECG_DATASET}/{k}.dat"}
    with zipfile.ZipFile(C.MIMIC_ECG_ZIP) as z:
        index = {i.filename: (i.header_offset, i.compress_size, i.compress_type) for i in z.infolist() if i.filename in wanted}
    if len(index) != len(wanted):
        raise FileNotFoundError(f"{len(wanted) - len(index)} WFDB members missing from the ECG zip")
    return index


_READER = None


def init_worker(index: dict) -> None:
    """Decoding process initialization: read_wfdb_fmt16_millivolts gets the zip through the module global _open_mimic_ecg_zip,
    replaced here by the compact index reader."""
    global _READER
    _READER = CompactZip(C.MIMIC_ECG_ZIP, index)
    MD._open_mimic_ecg_zip = lambda path, pid: _READER


def decode_mv(key: str) -> np.ndarray:
    return MD.read_wfdb_fmt16_millivolts(f"{C.MIMIC_ECG_DATASET}/{key}.hea", zip_path=C.MIMIC_ECG_ZIP)


# ---------------------------------------------------------------- cache
class Cache:
    def __init__(self):
        self.array = np.load(V.S10 / "mimic_v2_float16.npy", mmap_mode="r")
        idx = pd.read_csv(V.S10 / "mimic_v2_index.csv.gz")
        self.row = dict(zip(idx.path.astype(str), idx.cache_row))
        self.qc = dict(zip(idx.path.astype(str), idx.qc_pass.astype(bool)))

    def rows(self, paths) -> np.ndarray:
        return np.asarray([self.row[str(p)] for p in paths], dtype=np.int64)

    def passes(self, paths) -> np.ndarray:
        return np.asarray([self.qc.get(str(p), False) for p in paths], dtype=bool)


class BatchDataset(Dataset):
    """Each sample is a whole batch: given an array of cache row indices, returns a [B,12,5000] float16 tensor."""

    def __init__(self, array, batches, labels):
        self.array, self.batches, self.labels = array, batches, labels

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        rows = self.batches[i]
        order = np.argsort(rows)  # Sequential memmap reads are faster; the order is restored afterwards
        x = np.empty((len(rows), 12, T), dtype=np.float16)
        x[order] = self.array[rows[order]]
        return torch.from_numpy(x), torch.from_numpy(self.labels[i])


def loader(array, batches, labels, workers: int = 6):
    return DataLoader(BatchDataset(array, batches, labels), batch_size=None, shuffle=False, num_workers=workers,
                      pin_memory=True, prefetch_factor=4 if workers else None, persistent_workers=False)


def patient_batches(ptr: np.ndarray, rows: np.ndarray, y: np.ndarray, epochs: int, batch: int, rng: np.random.Generator):
    """Patient-level sampling: ptr/rows are CSR (the candidate rows of patient p are rows[ptr[p]:ptr[p+1]]), and y is aligned with rows.
    One row is drawn uniformly per patient per epoch, then shuffled and cut into batches (the incomplete last batch is dropped).
    Returns (list of batch row indices, list of batch labels, steps per epoch)."""
    n = len(ptr) - 1
    counts = np.diff(ptr)
    per_epoch = n // batch
    out_rows, out_y = [], []
    for _ in range(epochs):
        pick = ptr[:-1] + (rng.random(n) * counts).astype(np.int64)
        perm = rng.permutation(n)[: per_epoch * batch]
        chosen = pick[perm]
        for b in range(per_epoch):
            sel = chosen[b * batch:(b + 1) * batch]
            out_rows.append(rows[sel])
            out_y.append(y[sel].astype(np.float32))
    return out_rows, out_y, per_epoch


def csr(groups: pd.Series, values: np.ndarray, labels: np.ndarray):
    """groups: patient ID of each row (aligned with values/labels). Returns (ptr, rows, y, patient_ids) sorted by patient."""
    order = np.argsort(groups.to_numpy(), kind="stable")
    g = groups.to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ptr = np.r_[starts, len(g)].astype(np.int64)
    return ptr, np.asarray(values)[order], np.asarray(labels)[order], g[starts]


# ---------------------------------------------------------------- augmentation (GPU)
def augment(x: torch.Tensor, gen: torch.Generator, recipe: str = "v2") -> torch.Tensor:
    """x: float32 [B,12,T], already on the GPU. recipe="v2": circular shift; recipe="v1": zero-padded shift, then a gain of U(.9,1.1).
    The other steps are the same."""
    b, leads, n = x.shape
    dev = x.device
    u = lambda *shape: torch.rand(*shape, device=dev, generator=gen)  # noqa: E731
    shift = torch.randint(-100, 101, (b,), device=dev, generator=gen)
    t = torch.arange(n, device=dev)
    src = (t[None, :] - shift[:, None]) % n
    x = torch.gather(x, 2, src[:, None, :].expand(b, leads, n))
    if recipe == "v1":
        wrapped = ((shift[:, None] > 0) & (t[None, :] < shift[:, None])) | ((shift[:, None] < 0) & (t[None, :] >= n + shift[:, None]))
        x = x.masked_fill(wrapped[:, None, :], 0.0)
        x = x * (0.9 + 0.2 * u(b, 1, 1))
    freq, phase = 0.05 + 0.45 * u(b, 1, 1), 2 * np.pi * u(b, 1, 1)
    amp = 0.04 * u(b, leads, 1)
    x = x + amp * torch.sin(2 * np.pi * freq * (t.float() / C.FS)[None, None, :] + phase)
    x = x + 0.008 * torch.randn(x.shape, device=dev, generator=gen)
    drop = u(b) < 0.05
    if drop.any():
        lead = torch.randint(0, leads, (b,), device=dev, generator=gen)
        mask = torch.zeros(b, leads, 1, device=dev, dtype=torch.bool)
        mask[torch.arange(b, device=dev)[drop], lead[drop]] = True
        x = x.masked_fill(mask, 0.0)
    return x.clamp_(-12, 12)
