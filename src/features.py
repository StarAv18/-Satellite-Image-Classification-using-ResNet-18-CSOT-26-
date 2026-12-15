from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .data import dataset, transform
from .model import Encoder

if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    d, df = dataset(42)
    df.to_csv("artifacts/manifest.csv", lineterminator="\n", index=False)
    d.transform = transform(96)
    net = Encoder().eval()
    start = time.time()
    result = []
    with torch.no_grad():
        for i, (x, y) in enumerate(DataLoader(d, batch_size=64, num_workers=2)):
            result.append(net(x))
            if i % 25 == 0:
                print(i, time.time() - start, flush=True)
    torch.save(torch.cat(result), "artifacts/X.pt")
