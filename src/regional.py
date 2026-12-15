"""India-specific land cover head, sharing the frozen TerraWatch encoder."""

import hashlib
from pathlib import Path

import torch
from torch import nn

NAMES = ["Water", "Trees", "Crops", "Built"]


def new_head():
    return nn.Sequential(
        nn.BatchNorm1d(1920),
        nn.Dropout(0.4),
        nn.Linear(1920, 128),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(128, 4),
    )


class Regional(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.heads = nn.ModuleList(new_head() for _ in range(3))

    def forward(self, x):
        features = self.encoder(x)
        return torch.stack([h(features) for h in self.heads]).mean(0)


def regional_bundle(base, report):
    path = Path("release/india.pt")
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("India checkpoint mismatch")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (
        ck["labels"] != NAMES
        or ck["base"]
        != hashlib.sha256(Path("release/terra.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("Wrong label order or encoder")
    model = Regional(base[0].encoder)
    model.heads.load_state_dict(ck["state"])
    return model.eval(), dict(base[1], labels=NAMES, temperature=ck["temperature"])
