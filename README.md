# TerraWatch AI

**[Launch the live TerraWatch AI app](https://starav18--satellite-image-classification-using-resne-app-k5v5e4.streamlit.app/)**

Classify a Sentinel-2 RGB tile, inspect the evidence and review possible changes around Bengaluru. Developed by Aman Kumar IITDelhi.

![TerraWatch sample prediction](reports/demo.png)

[Open the executed learning notebook](Learn_TerraWatch.ipynb) · [Test metrics](reports/test.json) · Original notebooks [Week 2](archive/week_2_cv.ipynb) and [Week 3](archive/week3cv.ipynb)

## Which model should I use?

**India v1** is the default for classification and Bengaluru comparisons. Use it on Sentinel-2 tiles dominated by water, trees, crops or built-up land. It agreed with expert annotations on **577/652 tiles (88.50%)** across 20 Indian sites. Pooling the old model into the same four groups gave 83.74%. The observed gain is uncertain across locations. [Read the comparison and limitations](reports/REGIONAL.md).

**EuroSAT** retains the original ten classes. Its European benchmark covers a different task. Select it when you need labels such as River or Highway.

## Deploy

[Deploy TerraWatch on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=StarAv18%2F-Satellite-Image-Classification-using-ResNet-18-CSOT-26-&branch=main&mainModule=app.py). Sign in with GitHub, verify main and app.py, then choose Python 3.12 under Advanced settings. Linux x86-64 uses checksum-pinned CPU wheels. No secrets are required for public Sentinel-2 data.

## Start locally

Use Python 3.12 (tested on Linux 3.12.14). From the checkout run the following in Bash.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m streamlit run app.py
```

On Windows PowerShell create the environment with `py -3.12 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1`. Run the same Python commands after activation. To deploy with Streamlit Community Cloud, select this repository, main, app.py and Python 3.12. Use the CPU wheels on resource-constrained hosts. Test an upload, Grad-CAM, live imagery and both report formats after deployment.

The offline classifier includes fourteen validation examples, release/terra.pt and release/india.pt. Restore the model and report from the same revision. The app checks the SHA-256 recorded in reports/test.json and reports/regional.json before loading. Use only trusted revisions. Uploads are processed in memory. Avoid photos and screenshots. Supply a square satellite patch about 640 m across.

## Original EuroSAT model evidence

3,936 correct of 4,050 held-out tiles (97.19% accuracy, macro-F1 0.9706). Permanent crop had the lowest recall at 92.8%. Scores are temperature-scaled model outputs. A high score can occur even on an unfamiliar image. Grad-CAM is a coarse view of the last block only. The manual review thresholds are heuristics.

[EuroSAT RGB](https://github.com/phelber/EuroSAT) by Helber et al., derived from Copernicus Sentinel-2. Samples retain source filenames. The official download was inaccessible during training. We used [this mirror at 8ec5d20](https://github.com/HasanBank/EuroSat-DataSet/tree/8ec5d20ec521da8c77d23aee1d9ea5ab3551e299), checked counts and exact cross-split file hashes, but could not verify byte equivalence with the official archive. The stratified random split (seed 42, 18,900 / 4,050 / 4,050) does not rule out spatial dependence. An independent evaluation on 652 tiles from 20 Indian sites found **63.19% agreement across four broad groups**. See the [India validation report](reports/INDIA.md) for coverage, class mapping and limitations. This does not establish nationwide or Bengaluru accuracy.

## Reproduce

The training scripts use torchvision EuroSAT. For the identical input place the mirror's ten class folders under data/eurosat/2750. Otherwise torchvision downloads its own archive. Run these from the project root in a separate experimental checkout or back up the paired report before evaluating a different model.

```bash
python -m src.train --smoke
python -m src.features
python -m src.train --features --epochs 16 --batch-size 256
python -m src.evaluate --checkpoint artifacts/best.pt --split val
```

The release uses frozen ImageNet ResNet-18 at 96 px, pooled statistics across four layers and three independently fitted heads. Selection uses validation macro-F1 and temperature uses validation log loss. The manifest and cached features go under artifacts. Regenerate both if inputs change. To evaluate the shipped model use `python -m src.evaluate --checkpoint release/terra.pt --split test`. This replaces reports/test.json. Keep test data out of tuning. Exact training results can vary across hardware.

The alternative `python -m src.train --seed 42 --epochs 10 --batch-size 32` fine-tunes at 224 px with augmentation. Only its single-batch smoke check was run. It overwrites artifacts/best.pt.

## Change review

Click near Bengaluru to select a 3.2 km square. Compare January–February observations using the Microsoft Planetary Computer STAC and signed Sentinel-2 L2A assets. Network access to the catalog, Azure storage and map tiles is required. The search examines up to six low-cloud candidates per window under 20% scene cloud. Both are warped to a shared 10 m EPSG:32643 grid. RGB uses bilinear resampling, asset scale/offset or raster metadata (fallback scale 0.0001, offset −0.1 from Sentinel-2 processing baseline 04.00 onward and zero before that), then linear clipping at 0.30 reflectance. Check radiometry against scene metadata before interpreting changes. The single-date Indian benchmark does not establish accuracy for changes in Bengaluru.

Nearest-neighbour SCL classes 4–6 define usable pixels. Common coverage must reach 90% per tile. Excluded pixels are filled identically. Tile IDs run left to right from the top. Orange outlines flag differing dominant labels. Cloud, seasonal and sensor effects can look like changes. Shares use only valid pairs and do not measure land area. Source imagery contains modified Copernicus Sentinel data. Offline tests cover identical scenes and cloud exclusion. A live browser check at 12.97° N, 77.59° E compared 18 February 2020 with 21 February 2025. All 25 pairs were usable and two were flagged for review by India v1. Both warrant manual review. Download the [review PDF](reports/regional_bengaluru.pdf) or [tile CSV](reports/regional_bengaluru.csv).
