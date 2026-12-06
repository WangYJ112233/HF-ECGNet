#!/usr/bin/env python3
"""Step 17. Selection of the HF-ECGNet-EF training configuration on out-of-fold predictions by a fixed rule (Table S1).

(no argument) writes outputs/3_ef/17_selection/decisions_ef.json (stops at the first unfinished stage, complete=false).
--verify  recomputes from the same out-of-fold tables; the result must be byte-identical to the file already written.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import config_ef as V3  # noqa: E402
from hflib import select as SEL  # noqa: E402


def main() -> None:
    V3.S17.mkdir(parents=True, exist_ok=True)
    path = V3.S17 / "decisions_ef.json"
    text = SEL.dumps(SEL.decide())
    if "--verify" in sys.argv:
        if path.read_text() != text:
            raise SystemExit("decisions_ef.json does not reproduce")
        print("decisions_ef.json reproduces byte for byte", flush=True)
        return
    path.write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
