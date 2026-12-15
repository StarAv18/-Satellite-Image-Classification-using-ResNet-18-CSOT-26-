import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, log_loss

from .data import dataset, labels
from .predict import batch, load


def evaluate(path, split):
    m, c = load(path)
    d, df = dataset(c["seed"])
    assert (
        hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        == c["split_hash"]
    )
    ids = df.index[df.split == split].tolist()
    scores = np.vstack(
        [
            batch((m, c), [d[j][0] for j in ids[i : i + 64]])
            for i in range(0, len(ids), 64)
        ]
    )
    y = df.label.iloc[ids]
    pred = scores.argmax(1)
    report = classification_report(y, pred, target_names=labels, output_dict=True)
    report.update(
        matrix=confusion_matrix(y, pred).tolist(),
        log_loss=log_loss(
            y, scores.astype(float) / scores.astype(float).sum(1, keepdims=True)
        ),
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        split_hash=c["split_hash"],
        temperature=c["temperature"],
    )
    print(report["accuracy"], report["macro avg"])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/" + split + ".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/best.pt")
    p.add_argument("--split", choices=["val", "test"], default="test")
    a = p.parse_args()
    evaluate(a.checkpoint, a.split)
