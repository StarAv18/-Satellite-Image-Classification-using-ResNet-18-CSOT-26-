import json
import re
import threading
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.predict import batch, decode, explain, labels, load

st.set_page_config(
    page_title="TerraWatch AI • Earth observation", page_icon="🌐", layout="wide"
)
torch.set_num_threads(2)
pretty = lambda s: re.sub(r"(?<!^)([A-Z])", r" \1", s).replace("Sea Lake", "Sea / Lake")
st.html(Path(__file__).with_name("dashboard.css"))
st.html("""
<section class="terra-hero" aria-labelledby="terra-title">
  <div class="terra-kicker">Earth observation studio</div>
  <h1 id="terra-title">TerraWatch <span>AI</span></h1>
  <p>Identify land cover from satellite imagery and review what may have changed over time.</p>
  <div class="terra-chips"><span>Sentinel-2 imagery</span><span>10 land-cover classes</span><span>Bengaluru change review</span></div>
</section>
""")


def section(kicker, title, subtitle):
    """Render a heading from fixed, application-authored copy."""
    st.html(f"""<section class="terra-section">
        <div class="terra-kicker">{kicker}</div>
        <h2>{title}</h2><p>{subtitle}</p>
    </section>""")


@st.cache_resource
def cached(digest):
    return load(expected=digest), threading.Lock()


def classify():
    files = sorted(Path("samples").glob("*.jpg"))
    section(
        "01 / Tile lab", "Classify a satellite tile",
        "Start with a sample or upload a single RGB satellite tile covering roughly 640 × 640 m.",
    )
    a, b = st.columns([1, 1.1], gap="medium")
    with a, st.container(border=True):
        st.html('<div class="terra-label"><span class="terra-kicker">Input image</span><span class="terra-pill">RGB tile</span></div>')
        if files:
            sample = st.selectbox(
                "Sample scene",
                files,
                index=next(
                    (i for i, f in enumerate(files) if f.name.startswith("River")), 0
                ),
                format_func=lambda f: pretty(f.stem.split("_")[0]) + "  ·  EuroSAT",
            )
        with st.expander("Upload your own scene", expanded=not files):
            up = st.file_uploader(
                "JPG or PNG replaces the sample", type=["jpg", "jpeg", "png"]
            )
        if not up and not files:
            return
        try:
            im = decode(up.getvalue() if up else sample.read_bytes())
        except Exception:
            st.error(
                "Cannot read this image. Use a still JPG or PNG, 16–4096 pixels per side, up to 8 MB."
            )
            return
        if im.width != im.height:
            st.warning(
                "This scene will be resized to a square. Crop first for better results."
            )
        st.image(im, width="stretch")
        st.caption(
            f"{im.width} × {im.height} px   ·   RGB   ·   "
            + ("Your upload" if up else "EuroSAT / Copernicus Sentinel-2")
        )
    with b, st.container(border=True):
        with lock:
            p = batch(bundle, [im])[0]
        order = p.argsort()[::-1]
        top = order[0]
        st.html(
            f'<div class="terra-prediction"><span class="terra-kicker">Predicted land cover</span><strong>{pretty(labels[top])}</strong></div>'
        )
        st.caption("Top 3 model scores")
        for i in order[:3]:
            tone = " is-top" if i == top else ""
            st.html(
                f'<div class="terra-score{tone}"><div><span>{pretty(labels[i])}</span><b>{p[i]:.1%}</b></div>'
                f'<div class="terra-track" aria-hidden="true"><div style="width:{100 * p[i]:.1f}%"></div></div></div>'
            )
        if p[top] < 0.7 or p[top] - p[order[1]] < 0.25:
            st.warning("Ambiguous tile • review the alternatives manually.")
        st.caption(
            "Scores show the model’s preference, not certainty. Results on unfamiliar locations need extra review."
        )
        if st.toggle("Show Grad-CAM heatmap"):
            with lock:
                st.image(explain(bundle, im, top), width=260)
            st.caption(
                "Orange highlights positive influence at the last residual layer. Earlier layers also contribute. These are not land boundaries."
            )
        st.download_button(
            "Download all scores ↓",
            pd.DataFrame({"class": labels, "score": p})
            .sort_values("score", ascending=False)
            .to_csv(index=False),
            "scores.csv",
            "text/csv",
            width="stretch",
        )


def compare_ui():
    import folium
    from streamlit_folium import st_folium

    from src.change import compare, pdf
    from src.satellite import grid, scene

    section(
        "02 / Time comparison", "Compare land cover over time",
        "Pick a location near Bengaluru, choose two years, then review changes in predicted land cover.",
    )
    st.caption("Bengaluru • 3.2 km study area • January–February only • Live Sentinel-2 imagery")
    m = folium.Map(location=[12.97, 77.59], zoom_start=10)
    m.add_child(folium.LatLngPopup())
    click = st_folium(
        m,
        height=265,
        returned_objects=["last_clicked"],
        key="area",
        use_container_width=True,
    )
    pt = (click or {}).get("last_clicked") or dict(lat=12.97, lng=77.59)
    lat, lon = pt["lat"], pt["lng"]
    st.caption(f"Centre   {lat:.5f}° N   {lon:.5f}° E")
    a, b = st.columns(2)
    old = a.selectbox("Earlier year", range(2018, 2026), index=2)
    new = b.selectbox(
        "Later year", range(old + 1, 2027), index=None, placeholder="Choose year"
    )
    if not new:
        st.info("Choose a later year to enable the comparison.")
        return
    key = (lat, lon, old, new)
    if st.button("Compare observations", type="primary"):
        st.session_state.pop("pair", None)
        try:
            with st.spinner("Searching for clear Sentinel-2 scenes…"):
                g = grid(lat, lon)
                first, last = scene(g, old), scene(g, new)
                with lock:
                    images, df = compare(first, last, bundle)
                st.session_state.pair = (key, first, last, images, df)
        except ValueError as e:
            st.warning(
                str(e)
                if "Choose a point" in str(e)
                else "Invalid scene. Try another area."
            )
        except Exception:
            st.warning(
                "No usable imagery or catalog unavailable. Retry to refresh access, or choose another centre or year."
            )
    pair = st.session_state.get("pair")
    if not pair or pair[0] != key:
        return
    _, first, last, images, df = pair
    info = [f"Centre {lat:.5f}, {lon:.5f}"] + [
        s[2] + "   " + s[3] for s in [first, last]
    ]
    st.subheader("Before and after")
    overlay = st.toggle("Review grid", True)
    for i, (column, s) in enumerate(zip(st.columns(2), [first, last])):
        column.markdown("**Earlier observation**" if i == 0 else "**Later observation**")
        column.image(
            images[i] if overlay else s[0], caption=info[i + 1], width="stretch"
        )
    st.caption(
        "Modified Copernicus Sentinel-2 via Microsoft Planetary Computer • Orange = changed label. Dark = excluded (<90% joint coverage)."
    )
    if df.empty:
        st.warning("0 of 25 pairs usable.")
        return
    review, coverage = st.columns(2)
    review.metric("Flagged for review", int(df.changed.sum()))
    coverage.metric("Usable tile pairs", f"{len(df)} / 25")
    st.caption(
        "Review manually. Shares describe dominant tile labels, not area. The Indian sample measured single-date labels only. Bengaluru change detection remains unvalidated."
    )
    st.bar_chart(
        pd.DataFrame(
            {c: df[c].value_counts(normalize=True) * 100 for c in ["before", "after"]}
        ).fillna(0),
        stack=False,
        y_label="Valid tiles (%)",
    )
    st.dataframe(df, hide_index=True)
    st.download_button(
        "Tile CSV",
        df.assign(latitude=lat, longitude=lon, earlier=info[1], later=info[2]).to_csv(
            index=False
        ),
        "tiles.csv",
        "text/csv",
    )
    st.download_button(
        "Review PDF", pdf(images, df, info), "review.pdf", "application/pdf"
    )


def main():
    global bundle, lock
    try:
        report = json.loads(Path("reports/test.json").read_text())
        bundle, lock = cached(report["sha256"])
    except (OSError, ValueError, KeyError, RuntimeError):
        st.error(
            "Restore release/terra.pt and reports/test.json from the same Git revision or retrain and evaluate as described in README."
        )
        return
    classify_tab, map_tab, details = st.tabs(
        ["Classify", "Compare", "Model details"], on_change="rerun"
    )
    if classify_tab.open:
        classify()
    if map_tab.open:
        compare_ui()
    if details.open:
        section(
            "03 / Model evidence", "What the model was tested on",
            "See the EuroSAT benchmark and the separate India evaluation. The two tests use different class definitions.",
        )
        india = json.loads(Path("reports/india.json").read_text())
        if india["sha256"] == report["sha256"]:
            st.subheader("India · independent evaluation")
            a, b, c = st.columns(3)
            a.metric("Four-group agreement", f"{india['accuracy']:.2%}")
            b.metric("Macro F1", f"{india['metrics']['macro avg']['f1-score']:.3f}")
            c.metric("Eligible tiles", f"{india['tested']} / {india['candidates']:,}")
            st.caption(
                f"{india['correct']} matches across {india['sites']} sites in 2018–19. Expert annotations from Dynamic World Test Tiles. The sample does not establish nationwide, Bengaluru or change-detection accuracy."
            )
            with st.expander("India · class results and method"):
                st.dataframe(
                    pd.DataFrame(
                        {
                            k: india["metrics"][k]
                            for k in ("Water", "Trees", "Crops", "Built")
                        }
                    ).T
                )
                lo, hi = india["interval"]
                st.write(
                    f"95% scene bootstrap interval for agreement: {lo:.1%}–{hi:.1%}. A tile needed ≥90% valid pixels and an expert majority over half the full tile. The four groups combine related EuroSAT classes. Unmatched predictions count as errors."
                )
                st.markdown(
                    "[Read the validation report and exclusions](https://github.com/StarAv18/-Satellite-Image-Classification-using-ResNet-18-CSOT-26-/blob/main/reports/INDIA.md)"
                )
                st.download_button(
                    "Download India evaluation CSV",
                    Path("reports/india_tiles.csv").read_bytes(),
                    "india_tiles.csv",
                    "text/csv",
                )
        st.subheader("EuroSAT · 10 classes")
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{report['accuracy']:.2%}")
        b.metric("Macro F1", f"{report['macro avg']['f1-score']:.3f}")
        c.metric("Held-out tiles", "4,050")
        st.write(
            "ResNet-18 • Three classification heads • Temperature scaling on validation data"
        )
        st.caption(
            "EuroSAT RGB • Helber et al. • Seed 42 • Stratified 70/15/15. Nearby tiles can appear in different splits. This test does not establish performance in Bengaluru."
        )
        st.dataframe(pd.DataFrame({k: report[k] for k in labels}).T)
        st.markdown("**Confusion matrix** · rows are truth, columns are predictions")
        st.dataframe(pd.DataFrame(report["matrix"], index=labels, columns=labels))
        st.caption("Checkpoint SHA-256 • " + report["sha256"])


main()
st.html("""<footer class="terra-footer">
    <span><strong>TerraWatch AI</strong> · Developed by Aman Kumar, IIT Delhi</span>
    <span>Research prototype · Review predictions before use</span>
</footer>""")
