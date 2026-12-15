import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms as T
from torchvision.datasets import EuroSAT

labels = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def transform(size, train=False):
    return T.Compose(
        [T.Resize((size, size))]
        + (
            [
                T.RandomHorizontalFlip(),
                T.RandomChoice([T.RandomRotation((a, a)) for a in range(0, 360, 90)]),
            ]
            if train
            else []
        )
        + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )


def dataset(seed):
    d = EuroSAT("data", download=not Path("data/eurosat/2750").exists())
    assert len(d) == 27000 and d.classes == labels
    y = np.array(d.targets)
    train, rest = train_test_split(
        np.arange(len(d)), test_size=0.3, stratify=y, random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=y[rest], random_state=seed
    )
    paths = [Path(p) for p, _ in d.samples]
    df = pd.DataFrame(
        dict(
            path=[p.as_posix() for p in paths],
            label=y,
            sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
            split="train",
        )
    )
    df.loc[val, "split"] = "val"
    df.loc[test, "split"] = "test"
    assert df.groupby("sha256").split.nunique().max() == 1
    return d, df
