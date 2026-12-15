import argparse
import copy
import hashlib
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torchvision.models import resnet18

from .data import dataset, transform
from .model import Classifier, Encoder


def fit(args):
    torch.manual_seed(args.seed)
    d, df = dataset(args.seed)
    Path("artifacts").mkdir(exist_ok=True)
    manifest = df.to_csv(index=False, lineterminator="\n").encode()
    digest = hashlib.sha256(manifest).hexdigest()
    y = torch.tensor(d.targets)
    tr, va = [torch.tensor(df.index[df.split == s].tolist()) for s in ("train", "val")]

    def loader(ids, training):
        subset = torch.utils.data.Subset(copy.copy(d), ids.tolist())
        subset.dataset.transform = transform(224, training)
        return torch.utils.data.DataLoader(
            subset, batch_size=args.batch_size, shuffle=training, num_workers=2
        )

    if args.features:
        if Path("artifacts/manifest.csv").read_bytes() != manifest:
            raise ValueError("Regenerate features for this split")
        X = torch.load("artifacts/X.pt", weights_only=True)
        model = Classifier(3)
        model.encoder = Encoder()
        nets = model.heads
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = resnet18(weights="DEFAULT")
        model.fc = nn.Linear(512, 10)
        model.to(device)
        nets = [model]
        if not args.smoke:
            Path("artifacts/split.csv").write_bytes(manifest)
    logits = []
    for net in nets:
        opt = torch.optim.AdamW(
            net.parameters()
            if args.features
            else [
                {"params": list(net.parameters())[:-2], "lr": 0.0001},
                {"params": net.fc.parameters()},
            ],
            lr=0.001,
        )
        best = -1
        for epoch in range(args.epochs):
            net.train()
            batches = (
                (
                    (X[i], y[i])
                    for i in tr[torch.randperm(len(tr))].split(args.batch_size)
                )
                if args.features
                else loader(tr, True)
            )
            for x, target in batches:
                if len(x) < 2:
                    continue
                opt.zero_grad()
                loss = nn.functional.cross_entropy(net(x.to(device)), target.to(device))
                loss.backward()
                opt.step()
                if args.smoke:
                    print("smoke loss", loss.item())
                    return
            net.eval()
            with torch.no_grad():
                z = (
                    net(X[va])
                    if args.features
                    else torch.cat(
                        [net(x.to(device)).cpu() for x, _ in loader(va, False)]
                    )
                )
            score = f1_score(y[va], z.argmax(1), average="macro")
            if score > best:
                best = score
                state = copy.deepcopy(net.state_dict())
                prediction = z
        print("Best validation macro F1", best, flush=True)
        net.load_state_dict(state)
        logits.append(prediction)
    z = torch.stack(logits).mean(0)
    temp = min(
        [i / 100 for i in range(50, 251, 2)],
        key=lambda t: nn.functional.cross_entropy(z / t, y[va]).item(),
    )
    print("Validation F1", f1_score(y[va], z.argmax(1), average="macro"), "T", temp)
    torch.save(
        dict(
            state_dict=model.cpu().state_dict(),
            labels=d.classes,
            class_to_idx=d.class_to_idx,
            seed=args.seed,
            split_hash=digest,
            size=96 if args.features else 224,
            normalization="ImageNet",
            heads=3 if args.features else 0,
            temperature=temp,
        ),
        "artifacts/best.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ["smoke", "features"]:
        p.add_argument("--" + flag, action="store_true")
    for flag, v in [("seed", 42), ("epochs", 10), ("batch-size", 32)]:
        p.add_argument("--" + flag, type=int, default=v)
    fit(p.parse_args())
