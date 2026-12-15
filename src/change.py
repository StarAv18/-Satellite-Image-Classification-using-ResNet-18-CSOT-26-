from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .predict import batch


def compare(a, b, bundle):
    labels = bundle[1]["labels"]
    valid = a[1] & b[1]
    if valid.shape != (320, 320) or any(
        s[0].size != (320, 320) or s[1].shape != (320, 320) for s in (a, b)
    ):
        raise ValueError("Grid mismatch")
    previews = [s[0].copy() for s in (a, b)]
    tiles = []
    rows = []
    boxes = []
    for i in range(25):
        x, y = i % 5 * 64, i // 5 * 64
        box = x, y, x + 63, y + 63
        ok = valid[y : y + 64, x : x + 64]
        if ok.mean() < 0.9:
            for im in previews:
                ImageDraw.Draw(im, "RGBA").rectangle(box, fill=(15, 24, 35, 170))
            continue
        boxes.append(box)
        rows.append(dict(tile=i + 1, coverage=ok.mean()))
        for s in (a, b):
            crop = np.array(s[0])[y : y + 64, x : x + 64]
            crop[~ok] = [123, 116, 103]
            tiles.append(Image.fromarray(crop))
    if tiles:
        scores = batch(bundle, tiles)
        for row, box, p, q in zip(rows, boxes, scores[::2], scores[1::2]):
            changed = bool(p.argmax() != q.argmax())
            row.update(
                before=labels[p.argmax()],
                after=labels[q.argmax()],
                score_before=p.max(),
                score_after=q.max(),
                changed=changed,
                low_score=bool(min(p.max(), q.max()) < 0.9),
            )
            for im in previews:
                ImageDraw.Draw(im).rectangle(
                    box,
                    outline="#ffab39" if changed else "white",
                    width=3 if changed else 1,
                )
    return previews, pd.DataFrame(rows)


def pdf(images, df, info):
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    buf = BytesIO()
    c = Canvas(buf)
    c.setTitle("TerraWatch | Review")
    c.setFont("Helvetica-Bold", 20)
    c.drawString(32, 790, "TerraWatch AI   /   Change review")
    c.setFont("Helvetica", 9)
    for i, line in enumerate(info):
        c.drawString(32, 763 - i * 14, line)
    for i, im in enumerate(images):
        c.drawImage(ImageReader(im), 32 + i * 267, 450, 253, 253)
    c.drawString(
        32,
        425,
        f"{len(df)} valid pairs   /   {df.changed.sum()} changed (orange)   /   Dominant labels only. Verify manually.",
    )
    for i, r in enumerate(df.itertuples()):
        c.drawString(
            32,
            400 - i * 13,
            f"{r.tile:02}      {r.before} ({r.score_before:.0%})   to   {r.after} ({r.score_after:.0%})      coverage {r.coverage:.1%}",
        )
    c.drawString(
        32,
        45,
        "Modified Copernicus Sentinel-2 data via Microsoft Planetary Computer   |   Developed by Aman Kumar IITDelhi",
    )
    c.save()
    return buf.getvalue()
