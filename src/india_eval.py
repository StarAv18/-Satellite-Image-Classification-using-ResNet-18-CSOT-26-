"""External evaluation of the unchanged app checkpoint on expert consensus."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from sklearn.metrics import classification_report

from .india_data import ROOT, SITES
from .predict import batch, labels, load

REFERENCE = {1: "Water", 2: "Trees", 5: "Crops", 7: "Built"}
GROUPS = {
    "Forest": "Trees",
    "River": "Water",
    "SeaLake": "Water",
    "AnnualCrop": "Crops",
    "PermanentCrop": "Crops",
    "Residential": "Built",
    "Industrial": "Built",
    "Highway": "Built",
}


def reference_tile(expert, valid):
    counts = np.bincount(expert[valid], minlength=11)
    counts[0] = 0
    winner = int(counts.argmax())
    support = counts[winner] / expert.size
    if valid.mean() < 0.9:
        return "low coverage", support
    if support <= 0.5:
        return "no majority", support
    return REFERENCE.get(winner, "unsupported"), support


def collect():
    rows = []
    tiles = []
    for site in SITES:
        name = site["filename"]
        with (
            rasterio.open(ROOT / (name + ".tif")) as src,
            np.load(ROOT / (name + ".npz")) as data,
        ):
            # Only the 1-indexed human consensus band. The "label" band is another model.
            expert = src.read(src.descriptions.index("lulc") + 1)
            valid, rgb = data["valid"], data["rgb"]
            assert expert.shape == valid.shape == (512, 512)
            for y in range(0, 512, 64):
                for x in range(0, 512, 64):
                    sl = np.s_[y : y + 64, x : x + 64]
                    ok = valid[sl]
                    truth, support = reference_tile(expert[sl], ok)
                    tile = rgb[sl].copy()
                    tile[~ok] = [123, 116, 103]
                    rows.append(
                        dict(
                            site=name,
                            scene=str(data["scene"]),
                            row=y // 64,
                            col=x // 64,
                            valid=ok.mean(),
                            support=support,
                            reference=truth,
                            rgb_sha256=hashlib.sha256(tile.tobytes()).hexdigest(),
                        )
                    )
                    if truth in REFERENCE.values():
                        tiles.append(Image.fromarray(tile))
    return pd.DataFrame(rows), tiles


def summarize(df, digest):
    eligible = df.reference.isin(REFERENCE.values())
    scored = df[eligible]
    assert scored.rgb_sha256.is_unique
    report = classification_report(
        scored.reference,
        scored.predicted,
        labels=list(REFERENCE.values()),
        output_dict=True,
        zero_division=0,
    )
    groups = scored.groupby("scene").correct.agg(["sum", "count"]).to_numpy(float)
    draws = np.random.default_rng(42).choice(len(groups), (10000, len(groups)))
    n, total = groups[draws].sum(axis=1).T
    return dict(
        sha256=digest,
        sites=int(scored.site.nunique()),
        scenes=len(groups),
        candidates=len(df),
        excluded=df.loc[~eligible, "reference"].value_counts().to_dict(),
        tested=len(scored),
        correct=int(scored.correct.sum()),
        accuracy=float(scored.correct.mean()),
        interval=np.quantile(n / total, [0.025, 0.975]).tolist(),
        metrics=report,
    )


def evaluate():
    digest = json.loads(Path("reports/test.json").read_text())["sha256"]
    model = load(expected=digest)
    df, tiles = collect()
    keep = df.reference.isin(REFERENCE.values())
    scores = np.vstack(
        [batch(model, tiles[i : i + 32]) for i in range(0, len(tiles), 32)]
    )
    df.loc[keep, "original"] = np.array(labels)[scores.argmax(1)]
    df.loc[keep, "score"] = scores.max(1)
    df.loc[keep, "predicted"] = df.loc[keep, "original"].map(GROUPS).fillna("Other")
    df["correct"] = (df.reference == df.predicted).where(keep).astype("boolean")
    summary = summarize(df, digest)
    df.to_csv("reports/india_tiles.csv", index=False)
    Path("reports/india.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    print(pd.crosstab(df.reference, df.predicted))


if __name__ == "__main__":
    evaluate()
