import hashlib
import json
import re
import threading
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.predict import batch, decode, explain, labels, load
from src.regional import regional_bundle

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
  <div class="terra-chips"><span>Sentinel-2 imagery</span><span>India · 4 groups / EuroSAT · 10 classes</span><span>Bengaluru change review</span></div>
</section>
""")


def section(kicker, title, subtitle):
    """Render a heading from fixed, application-authored copy."""
    st.html(f"""<section class="terra-section">
        <div class="terra-kicker">{kicker}</div>
        <h2>{title}</h2><p>{subtitle}</p>
    </section>""")


@st.cache_resource
def cached(digest, india_digest):
    base = load(expected=digest)
    return base, regional_bundle(base, {"sha256": india_digest}), threading.Lock()


def classify():
    section(
        "01 / Tile lab",
        "Classify a satellite tile",
        "Start with a sample or upload a single RGB satellite tile covering roughly 640 × 640 m.",
    )
    is_india = (
        st.radio(
            "Choose a model",
            ["India · 4 groups", "EuroSAT · 10 classes"],
            horizontal=True,
            index=0,
        )
        == "India · 4 groups"
    )
    selected = regional if is_india else bundle
    names = selected[1]["labels"]
    files = (
        sorted(Path("samples/india").glob("*.png"))
        if is_india
        else sorted(Path("samples").glob("*.jpg"))
    )
    if is_india:
        st.caption(
            "India covers water, trees, crops and built-up land. It always chooses among these four. Avoid bare ground, grassland, clouds and mixed scenes."
        )
    st.caption(
        "Use a 64 × 64 pixel RGB tile. Photos, map labels and city-scale screenshots can mislead the model."
    )
    a, b = st.columns([1, 1.1], gap="medium")
    with a, st.container(border=True):
        st.html(
            '<div class="terra-label"><span class="terra-kicker">Input image</span><span class="terra-pill">RGB tile</span></div>'
        )
        if files:
            sample = st.selectbox(
                "Sample scene",
                files,
                index=next(
                    (
                        i
                        for i, f in enumerate(files)
                        if f.name.startswith("Kolkata" if is_india else "River")
                    ),
                    0,
                ),
                format_func=lambda f: (
                    pretty(f.stem.split("_")[0])
                    + ("  ·  India" if is_india else "  ·  EuroSAT")
                ),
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
            + (
                "Your upload"
                if up
                else (
                    "India / modified Copernicus Sentinel-2"
                    if is_india
                    else "EuroSAT / Copernicus Sentinel-2"
                )
            )
        )
    # Clear previous downloads before a slow rerun updates the scores.
    output = b.empty()
    with output.container(border=True):
        with lock:
            p = batch(selected, [im])[0]
        order = p.argsort()[::-1]
        top = order[0]
        st.html(
            f'<div class="terra-prediction"><span class="terra-kicker">Predicted land cover</span><strong>{pretty(names[top])}</strong></div>'
        )
        st.caption("Top 3 model scores")
        for i in order[:3]:
            display_score = (
                "&gt;99.9%"
                if p[i] > 0.999
                else "&lt;0.1%"
                if p[i] < 0.001
                else f"{p[i]:.1%}"
            )
            tone = " is-top" if i == top else ""
            st.html(
                f'<div class="terra-score{tone}"><div><span>{pretty(names[i])}</span><b>{display_score}</b></div>'
                f'<div class="terra-track" aria-hidden="true"><div style="width:{100 * p[i]:.1f}%"></div></div></div>'
            )
        if p[top] < (0.9 if is_india else 0.7) or p[top] - p[order[1]] < 0.25:
            st.warning("Ambiguous tile • review the alternatives manually.")
        st.caption(
            "Scores rank model preferences. Even above 90%, some predictions were wrong. Verify important decisions against local evidence."
        )
        st.download_button(
            f"Download all scores · {pretty(names[top])} ↓",
            pd.DataFrame(
                {
                    "class": names,
                    "score": p,
                    "model": "India v1" if is_india else "EuroSAT",
                }
            )
            .sort_values("score", ascending=False)
            .to_csv(index=False),
            "scores.csv",
            "text/csv",
            key=f"scores-{is_india}-{hashlib.sha256(im.tobytes()).hexdigest()}",
            on_click="ignore",
            width="stretch",
        )
        if st.toggle("Show Grad-CAM heatmap"):
            with lock:
                st.image(explain(selected, im, top), width=260)
            st.caption(
                "Orange highlights positive influence at the last residual layer. Earlier layers also contribute. These are not land boundaries."
            )


def compare_ui():
    import folium
    from streamlit_folium import st_folium

    from src.change import compare, pdf
    from src.satellite import grid, scene

    section(
        "02 / Time comparison",
        "Compare land cover over time",
        "India v1 covers water, trees, crops and built-up land. Pick a location near Bengaluru, choose two years, then review changes in predicted land cover.",
    )
    st.caption(
        "Bengaluru • 3.2 km study area • January–February only • Live Sentinel-2 imagery"
    )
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
    key = (lat, lon, old, new, regional[1]["temperature"])
    if st.button("Compare observations", type="primary"):
        st.session_state.pop("pair", None)
        try:
            with st.spinner("Searching for clear Sentinel-2 scenes…"):
                g = grid(lat, lon)
                first, last = scene(g, old), scene(g, new)
                with lock:
                    images, df = compare(first, last, regional)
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
    info = [f"India v1   /   Centre {lat:.5f}, {lon:.5f}"] + [
        s[2] + "   " + s[3] for s in [first, last]
    ]
    st.subheader("Before and after")
    overlay = st.toggle("Review grid", True)
    for i, (column, s) in enumerate(zip(st.columns(2), [first, last])):
        column.markdown(
            "**Earlier observation**" if i == 0 else "**Later observation**"
        )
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
    uncertain = int((df.changed & df.low_score).sum())
    if uncertain:
        st.warning(
            f"{uncertain} of {df.changed.sum()} flagged pairs have a score below 90% on at least one date. Check both images before drawing conclusions."
        )
    st.caption(
        "Review manually, especially pairs with either score below 90%. Shares count dominant tile labels, not area. The Indian sample measured single-date labels only. Bengaluru change detection remains unvalidated."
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
        df.assign(
            model="India v1",
            latitude=lat,
            longitude=lon,
            earlier=info[1],
            later=info[2],
        ).to_csv(index=False),
        "tiles.csv",
        "text/csv",
    )
    st.download_button(
        "Review PDF", pdf(images, df, info), "review.pdf", "application/pdf"
    )


def main():
    global bundle, regional, lock
    try:
        report = json.loads(Path("reports/test.json").read_text())
        current = json.loads(Path("reports/regional.json").read_text())
        bundle, regional, lock = cached(report["sha256"], current["sha256"])
    except (OSError, ValueError, KeyError, RuntimeError):
        st.error(
            "Restore the checkpoints and reports from the same Git revision or retrain and evaluate as described in README."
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
            "03 / Model evidence",
            "What the model was tested on",
            "See the EuroSAT benchmark and the separate India evaluation. The two tests use different class definitions.",
        )
        st.subheader("India · regional model")
        a, b, c = st.columns(3)
        a.metric("Expert agreement", f"{current['accuracy']:.2%}")
        b.metric("Macro F1", f"{current['metrics']['macro avg']['f1-score']:.3f}")
        c.metric("Matches", f"{current['correct']} / {current['tested']}")
        st.caption(
            "Trained on 2021 Indian imagery with ESA WorldCover labels. Tested against Dynamic World expert annotations from 20 separate sites. This benchmark was previously used to assess the original model. It does not establish nationwide or change-detection accuracy."
        )
        lo, hi = current["interval"]
        st.write(
            f"95% scene bootstrap interval {lo:.1%}–{hi:.1%}. At scores ≥90%, {current['confident_correct']} of {current['confident']} predictions matched. The most common error was classifying crops as trees."
        )
        with st.expander("Regional results and comparison"):
            st.dataframe(
                pd.DataFrame(
                    {k: current["metrics"][k] for k in regional[1]["labels"]}
                ).T
            )
            st.write(
                f"Pooling the original model’s scores into four groups gave {current['pooled_correct'] / current['tested']:.2%}. The regional model gained 4.75 percentage points on this sample. The paired 95% interval spans −6.7 to +15.2 points, so the gain may not generalize."
            )
            st.markdown(
                "[Read the regional model report](https://github.com/StarAv18/-Satellite-Image-Classification-using-ResNet-18-CSOT-26-/blob/main/reports/REGIONAL.md)"
            )
            st.download_button(
                "Download regional evaluation CSV",
                Path("reports/regional_tiles.csv").read_bytes(),
                "regional_tiles.csv",
                "text/csv",
            )
        india = json.loads(Path("reports/india.json").read_text())
        if india["sha256"] == report["sha256"]:
            st.subheader("Original EuroSAT model on India")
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
                    "Download original evaluation CSV",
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
