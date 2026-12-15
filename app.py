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
st.html("""<style>
.block-container{max-width:1160px;padding:3.8rem 2rem 2rem}
[data-testid=stHeader]{background:transparent}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stVerticalBlock]:has(>div:first-child .panel){background:white;border-radius:18px}
[data-testid=stImage] img{border-radius:12px}
[data-baseweb=tab-list]{gap:32px}
[data-baseweb=tab] p{font-weight:600;font-size:16px}
.hero{position:relative;background:#0a3330;border-radius:20px;color:#fff;overflow:hidden;padding:28px 34px}
.hero:before{content:"";position:absolute;right:-100px;top:-140px;width:550px;height:430px;transform:rotate(-30deg);background:repeating-radial-gradient(ellipse 50% 27%,transparent 0 12px,rgba(148,247,184,.42) 13px,transparent 14px);mask-image:radial-gradient(ellipse,black,transparent 73%)}
.hero strong{font-size:clamp(30px,4vw,46px);letter-spacing:-2px;line-height:1.35}
.hero span{color:#b6f394}
.hero div{position:relative}
.kicker{font: bold 11px monospace;letter-spacing:2px;color:#18755d;text-transform:uppercase}
.hero .kicker{color:#b6f394}
.track{height:9px;background:#ebf1ee;border-radius:9px;margin:6px 0 18px}
.track div{height:9px;border-radius:9px}
.big{font-size:32px;letter-spacing:-1px;font-weight:700;margin:5px 0 16px}
.credit{text-align:center;color:#48645d;border-top:1px solid #cedbd4;padding:24px;margin-top:26px;font-size:14px}
</style>""")
st.html("""<section class="hero">
<div class="kicker">◈ &nbsp; Earth observation &nbsp; / &nbsp; Sentinel-2</div>
<div><strong>TerraWatch <span>AI</span></strong><br>Explore land cover and review change from space.</div></section>""")


@st.cache_resource
def cached(digest):
    return load(expected=digest), threading.Lock()


def classify():
    files = sorted(Path("samples").glob("*.jpg"))
    st.caption(
        "Use a single RGB satellite tile covering about 640 × 640 m (64 × 64 pixels). Photos, labels and city-scale maps can mislead the model."
    )
    a, b = st.columns([1, 1.2], gap="large")
    with a:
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
            f'<div class="kicker panel">Dominant land cover</div><div class="big">{pretty(labels[top])}</div>'
        )
        for i in order[:3]:
            color = "#008366" if i == top else "#8cb8a9"
            st.html(
                f'<b>{pretty(labels[i])}</b><b style="float:right">{p[i]:.1%}</b><div class="track"><div style="background:{color};width:{100 * p[i]}%"></div></div>'
            )
        if p[top] < 0.7 or p[top] - p[order[1]] < 0.25:
            st.warning("Ambiguous tile • review the alternatives manually.")
        st.caption(
            "Scores describe the model’s preference. Even a high score can be wrong, especially outside Europe."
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

    st.subheader("Bengaluru • dry season")
    st.caption(
        "Click a centre for a 3.2 km square. Each year uses 1 January – 28 February. Live imagery requires network access."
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
    overlay = st.toggle("Review grid", True)
    for i, (column, s) in enumerate(zip(st.columns(2), [first, last])):
        column.image(
            images[i] if overlay else s[0], caption=info[i + 1], width="stretch"
        )
    st.caption(
        "Modified Copernicus Sentinel-2 via Microsoft Planetary Computer • Orange = changed label. Dark = excluded (<90% joint coverage)."
    )
    if df.empty:
        st.warning("0 of 25 pairs usable.")
        return
    st.subheader(f"{df.changed.sum()} flagged   ·   {len(df)} of 25 pairs usable")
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
st.html('<div class="credit">Developed by Aman Kumar IITDelhi</div>')
