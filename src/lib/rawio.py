"""Read tables directly from the raw zip files, without extracting them and without writing to the raw data directory."""
from __future__ import annotations

import zipfile

import pandas as pd

import config as C


def mimic_clinical(relative: str, **kwargs) -> pd.DataFrame:
    """Read a table inside mimic-iv-3.1.zip, e.g. hosp/admissions.csv.gz."""
    with zipfile.ZipFile(C.MIMIC_CLINICAL_ZIP) as archive:
        with archive.open(f"{C.MIMIC_CLINICAL_PREFIX}/{relative}") as stream:
            return pd.read_csv(stream, compression="gzip", **kwargs)


def mimic_clinical_chunks(relative: str, chunksize: int, **kwargs):
    """Read a large table (labevents) in chunks; the zip stays open inside the generator."""
    with zipfile.ZipFile(C.MIMIC_CLINICAL_ZIP) as archive:
        with archive.open(f"{C.MIMIC_CLINICAL_PREFIX}/{relative}") as stream:
            yield from pd.read_csv(stream, compression="gzip", chunksize=chunksize, **kwargs)


def mimic_ecg_csv(name: str, **kwargs):
    """Read record_list.csv and similar files in the root of the ECG zip; chunksize is passed by the caller."""
    archive = zipfile.ZipFile(C.MIMIC_ECG_ZIP)
    stream = archive.open(f"{C.MIMIC_ECG_DATASET}/{name}")
    return pd.read_csv(stream, **kwargs)
