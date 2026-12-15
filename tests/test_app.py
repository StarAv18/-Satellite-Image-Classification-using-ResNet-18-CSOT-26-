import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.change import compare, pdf
from src.predict import batch, decode, explain, load
from src.satellite import grid


@pytest.fixture(scope="module")
def bundle():
    return load(expected=json.loads(Path("reports/test.json").read_text())["sha256"])


def test_scores(bundle):
    im = decode(Path("samples/River_1022.jpg").read_bytes())
    p = batch(bundle, [im])[0]
    assert (
        p.argmax() == 8
        and len(p) == 10
        and np.isfinite(p).all()
        and np.isclose(p.sum(), 1)
    )
    assert explain(bundle, im, p.argmax()).size == im.size
    assert np.allclose(batch(bundle, [im])[0], p)
    print(p)


def test_upload():
    for gray in (10, 210):
        b = BytesIO()
        Image.new("L", (64, 64), gray).save(b, "PNG")
        assert decode(b.getvalue()).getpixel((0, 0)) == (gray,) * 3
    with pytest.raises(OSError):
        decode(b"broken")
    with pytest.raises(ValueError):
        decode(bytes(9 * 1024**2))
    with pytest.raises(FileNotFoundError):
        load("none.pt")
    with pytest.raises(ValueError):
        load(expected="bad")


def test_grid(bundle):
    g = grid(12.97, 77.59)
    assert g == grid(12.97, 77.59) and g.a == 10 and g.e == -10
    im = Image.new("RGB", (320, 320), "green")
    mask = np.ones((320, 320), bool)
    a = (im, mask)
    assert compare(a, (im, ~mask), bundle)[1].empty
    mask[:64, :64] = False
    images, df = compare(a, a, bundle)
    assert len(df) == 24 and not df.changed.any()
    assert pdf(images, df, ["fixture"]).startswith(b"%PDF")


def test_app():
    at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
    assert not at.exception and not at.error and at.toggle
    at.toggle[0].set_value(True).run()
    assert not at.exception


def test_radiometry():
    from src.satellite import reflectance_offset

    assert reflectance_offset("03.01") == 0
    assert 1800 * 0.0001 + reflectance_offset("05.11") == pytest.approx(800 * 0.0001)
