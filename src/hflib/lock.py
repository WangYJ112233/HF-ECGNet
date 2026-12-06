"""Read the HF-ECGNet-EF model specification file specification_ef.json (written by Step 18: members, recalibration parameters, thresholds, comparator models)."""
from __future__ import annotations

import json

import config_ef as V3


def load_spec() -> dict:
    return json.loads((V3.S18 / "specification_ef.json").read_text())
