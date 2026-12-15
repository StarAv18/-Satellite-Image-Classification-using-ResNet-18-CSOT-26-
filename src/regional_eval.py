"""Paired comparison on the existing expert reference, with no fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .india_eval import GROUPS, REFERENCE, collect, summarize
from .predict import batch, labels, load
from .regional import NAMES, regional_bundle


def evaluate():
    df, tiles = collect()
    keep = df.reference.isin(REFERENCE.values())
    prior = pd.read_csv("reports/india_tiles.csv")
    assert df.rgb_sha256.equals(prior.rgb_sha256)
    assert df.reference.equals(prior.reference)
    digest = hashlib.sha256(Path("release/india.pt").read_bytes()).hexdigest()
    base = load(expected=json.loads(Path("reports/test.json").read_text())["sha256"])
    regional = regional_bundle(base, {"sha256": digest})

    def predict(model):
        return np.vstack(
            [batch(model, tiles[i : i + 32]) for i in range(0, len(tiles), 32)]
        )

    old = predict(base)
    pooled = np.stack(
        [
            old[:, [GROUPS.get(label) == name for label in labels]].sum(1)
            for name in NAMES
        ],
        axis=1,
    ).astype(float)
    pooled /= pooled.sum(1, keepdims=True)
    new = predict(regional).astype(float)
    new /= new.sum(1, keepdims=True)
    truth = df.loc[keep, "reference"].map(NAMES.index).to_numpy()
    df.loc[keep, "predicted"] = np.array(NAMES)[new.argmax(1)]
    df.loc[keep, "score"] = new.max(1)
    df.loc[keep, "pooled"] = np.array(NAMES)[pooled.argmax(1)]
    df.loc[keep, "original"] = prior.loc[keep, "predicted"]
    df["correct"] = df.reference.eq(df.predicted).where(keep).astype("boolean")
    summary = summarize(df, digest)
    scored = df[keep].copy()
    scored["delta"] = scored.correct.astype(int) - scored.reference.eq(
        scored.pooled
    ).astype(int)
    sums = scored.groupby("scene").delta.agg(["sum", "count"]).to_numpy()
    sampled = np.random.default_rng(42).choice(len(sums), (10000, len(sums)))
    delta, n = sums[sampled].sum(1).T
    confident = new.max(1) >= 0.9
    summary.update(
        temperature=regional[1]["temperature"],
        pooled_correct=int((pooled.argmax(1) == truth).sum()),
        pooled_loss=log_loss(truth, pooled),
        loss=log_loss(truth, new),
        delta_interval=np.quantile(delta / n, [0.025, 0.975]).tolist(),
        confident=int(confident.sum()),
        confident_correct=int((new.argmax(1)[confident] == truth[confident]).sum()),
    )
    print(summary)
    print(pd.crosstab(scored.reference, scored.predicted))
    Path("reports/regional.json").write_text(json.dumps(summary, indent=2) + "\n")
    scored.drop(columns="delta").to_csv("reports/regional_tiles.csv", index=False)


if __name__ == "__main__":
    evaluate()
