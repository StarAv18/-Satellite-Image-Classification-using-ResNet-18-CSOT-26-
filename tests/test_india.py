import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.india_eval import GROUPS, REFERENCE, reference_tile, summarize


def test_coverage_and_majority():
    valid = np.ones((64, 64), bool)
    truth = np.zeros_like(valid, dtype="uint8")
    truth[:32] = 2
    assert reference_tile(truth, valid)[0] == "no majority"
    truth[32, 0] = 2
    assert reference_tile(truth, valid)[0] == "Trees"
    valid[:7] = False
    assert reference_tile(truth, valid)[0] == "low coverage"
    assert (
        reference_tile(np.full_like(truth, 6), ~np.zeros_like(valid))[0]
        == "unsupported"
    )


def test_india_report():
    audit = pd.read_csv("reports/india_tiles.csv")
    assert len(audit) == 21 * 64
    assert not audit.duplicated(["site", "row", "col"]).any()
    scored = audit[audit.reference.isin(REFERENCE.values())]
    assert (scored.valid >= 0.9).all() and (scored.support > 0.5).all()
    assert scored.predicted.equals(scored.original.map(GROUPS).fillna("Other"))
    assert (scored.reference == scored.predicted).equals(scored.correct.astype(bool))
    digest = json.loads(Path("reports/test.json").read_text())["sha256"]
    assert summarize(audit, digest) == json.loads(
        Path("reports/india.json").read_text()
    )
