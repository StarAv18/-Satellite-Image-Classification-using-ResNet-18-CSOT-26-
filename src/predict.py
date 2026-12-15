import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import resnet18

from .data import labels, transform
from .model import Classifier


def decode(raw):
    if len(raw) > 8 * 1024**2:
        raise ValueError("Maximum upload is 8 MB.")
    with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as im:
        if (
            min(im.size) < 16
            or max(im.size) > 4096
            or getattr(im, "is_animated", False)
        ):
            raise ValueError("Use one still image, 16–4096 pixels per side.")
        return ImageOps.exif_transpose(im).convert("RGB")


def load(path="release/terra.pt", expected=None):
    data = Path(path).read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Checkpoint mismatch")
    c = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if c["labels"] != labels or c["normalization"] != "ImageNet":
        raise ValueError("Incompatible weights")
    m = Classifier(c["heads"]) if c["heads"] else resnet18(num_classes=10)
    m.load_state_dict(c.pop("state_dict"))
    return m.eval(), c


def batch(bundle, images):
    m, c = bundle
    with torch.inference_mode():
        z = (
            m(torch.stack([transform(c["size"])(im) for im in images]))
            / c["temperature"]
        )
        if not torch.isfinite(z).all():
            raise ValueError("Invalid logits")
        return z.softmax(1).numpy()


def explain(bundle, im, index):
    from captum.attr import LayerGradCam

    m, c = bundle
    layer = (m.encoder.net if c["heads"] else m).layer4[-1]
    with torch.enable_grad():
        a = LayerGradCam(m, layer).attribute(
            transform(c["size"])(im)[None], target=int(index), relu_attributions=True
        )
        a = (
            torch.nn.functional.interpolate(a, size=im.size[::-1], mode="bilinear")[
                0, 0
            ]
            .detach()
            .numpy()
        )
    a = a / max(1e-8, a.max())
    return Image.fromarray(
        (
            np.asarray(im) * (1 - 0.65 * a[..., None])
            + a[..., None] * np.array([165, 72, 8])
        ).astype("uint8")
    )
