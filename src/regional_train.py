"""Train with WorldCover labels only. Never use expert test tiles to fit or calibrate."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn

from .predict import load, transform
from .regional import NAMES, Regional
from .regional_data import POINTS, ROOT, distance

VALIDATION = {1, 7, 13, 14, 19, 22, 29, 33, 34, 39, 43, 46, 49, 51, 55, 61}
CODES = {80: 0, 10: 1, 40: 2, 50: 3}


def extract(i, encoder):
    f = ROOT / f"{i}.npz"
    out = ROOT / f"features{i}.pt"
    if out.exists():
        return
    with np.load(f) as d:
        ref, valid, rgb, scene = d["ref"], d["valid"], d["rgb"], str(d["scene"])
        assert (float(d["lat"]), float(d["lon"])) == POINTS[i] and distance(
            *POINTS[i]
        ) >= 60
    images = []
    targets = []
    for y in range(0, len(ref), 64):
        for x in range(0, len(ref), 64):
            sl = np.s_[y : y + 64, x : x + 64]
            ok = valid[sl]
            if ok.mean() < 0.9:
                continue
            counts = np.bincount(ref[sl][ok])
            code = int(counts.argmax())
            if code not in CODES or counts[code] <= 0.55 * 4096:
                continue
            tile = rgb[sl].copy()
            tile[~ok] = [123, 116, 103]
            targets.append(CODES[code])
            images.append(transform(96)(Image.fromarray(tile)))
    with torch.inference_mode():
        z = (
            torch.cat([encoder(t) for t in torch.stack(images).split(48)])
            if images
            else torch.empty(0, 1920)
        )
    torch.save((z, targets, scene), out)
    print(i, len(images), flush=True)


def extract_all():
    encoder = load()[0].encoder
    for i in range(len(POINTS)):
        if (ROOT / f"{i}.npz").exists():
            extract(i, encoder)


def train():
    torch.manual_seed(42)
    digest = json.loads(Path("reports/test.json").read_text())["sha256"]
    model = Regional(load(expected=digest)[0].encoder)
    rows = []
    features = []
    targets = []
    mask = []
    for i, p in enumerate(POINTS):
        z, t, scene = torch.load(ROOT / f"features{i}.pt", weights_only=True)
        val = i in VALIDATION
        rows.append(
            dict(
                id=i,
                latitude=p[0],
                longitude=p[1],
                split="validation" if val else "train",
                scene=scene,
                min_expert_km=round(distance(*p), 2),
                **{n: t.count(j) for j, n in enumerate(NAMES)},
            )
        )
        features.append(z)
        targets += t
        mask += [val] * len(t)
    manifest = pd.DataFrame(rows)
    assert manifest.groupby("scene").split.nunique().max() == 1
    manifest.to_csv("reports/regional_sites.csv", index=False)
    print(manifest.groupby("split")[NAMES].sum())
    X = torch.cat(features)
    y = torch.tensor(targets)
    val = torch.tensor(mask)
    train_ids = torch.where(~val)[0]
    logits = []
    for h in model.heads:
        optimizer = torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.01)
        best = -1
        for epoch in range(25):
            h.train()
            for idx in train_ids[torch.randperm(len(train_ids))].split(128):
                if len(idx) < 2:
                    continue
                loss = nn.functional.cross_entropy(h(X[idx]), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            h.eval()
            with torch.no_grad():
                z = h(X[val])
                f = f1_score(y[val], z.argmax(1), average="macro")
                if f > best:
                    state = copy.deepcopy(h.state_dict())
                    best = f
                    selected = z
        h.load_state_dict(state)
        logits.append(selected)
    z = torch.stack(logits).mean(0)
    t = min(
        np.arange(0.5, 3.01, 0.02),
        key=lambda s: nn.functional.cross_entropy(z / s, y[val]).item(),
    )
    print(
        "temperature",
        t,
        "val accuracy",
        float((z.argmax(1) == y[val]).float().mean()),
        "val F1",
        f1_score(y[val], z.argmax(1), average="macro"),
    )
    torch.save(
        dict(
            state=model.heads.state_dict(),
            base=digest,
            labels=NAMES,
            temperature=float(t),
        ),
        "release/india.pt",
    )


if __name__ == "__main__":
    extract_all()
    train()
