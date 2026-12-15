import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.metrics import f1_score
from src.predict import load, batch, explain
from src.regional import regional_bundle, NAMES
from src.regional_data import distance
from src.change import compare


def test_release_and_upload():
    base = load()
    report = json.loads(Path("reports/regional.json").read_text())
    model = regional_bundle(base, report)
    assert model[0].encoder is base[0].encoder
    with pytest.raises(ValueError):
        regional_bundle(base, dict(sha256="wrong"))
    images = [
        Image.open(f"samples/india/{name}.png")
        for name in ("Chilika", "Nilgiris", "Haryana", "Kolkata")
    ]
    p = batch(model, images)
    assert p.shape == (4, 4) and np.allclose(p.sum(axis=1), 1)
    assert [NAMES[i] for i in p.argmax(1)] == ["Water", "Trees", "Crops", "Built"]
    assert explain(model, images[0], 0).size == (64, 64)

    def tiled(image):
        return Image.fromarray(np.tile(np.array(image), (5, 5, 1))), np.ones(
            (320, 320), bool
        )

    _, rows = compare(tiled(images[0]), tiled(images[-1]), model)
    assert (
        rows.changed.all()
        and (rows.before == "Water").all()
        and (rows.after == "Built").all()
    )


def test_geography():
    sites = pd.read_csv("reports/regional_sites.csv")
    assert sites.groupby("scene").split.nunique().max() == 1
    assert min(distance(r.latitude, r.longitude) for r in sites.itertuples()) >= 60
    assert sites.groupby("split")[NAMES].sum().sum(axis=1).to_dict() == {
        "train": 5674,
        "validation": 1531,
    }


def test_paired_results():
    d = pd.read_csv("reports/regional_tiles.csv")
    old = (
        pd.read_csv("reports/india_tiles.csv")
        .dropna(subset=["predicted"])
        .reset_index(drop=True)
    )
    assert d.rgb_sha256.equals(old.rgb_sha256) and d.reference.equals(old.reference)
    r = json.loads(Path("reports/regional.json").read_text())
    assert len(d) == r["tested"]
    assert (d.predicted == d.reference).sum() == r["correct"]
    assert (d.pooled == d.reference).sum() == r["pooled_correct"]
    assert f1_score(d.reference, d.predicted, average="macro") == pytest.approx(
        r["metrics"]["macro avg"]["f1-score"]
    )
