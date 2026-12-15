# Original EuroSAT model · Indian evaluation

[See the current India v1 evaluation and matched comparison](REGIONAL.md).

**412 of 652 tiles agreed with the expert majority (63.19%).** Four-group macro-F1 was 0.736. These are results for selected Indian locations, not a national estimate or a measure of change detection. They cannot be directly compared to the 10-class EuroSAT result. There was no fine-tuning, recalibration or selection of model weights on these sites.

| Expert group | Correct / eligible | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| Water | 49 / 66 | 74.2% | 80.3% | 0.772 |
| Trees | 89 / 179 | 49.7% | 90.8% | 0.643 |
| Crops | 176 / 275 | 64.0% | 85.9% | 0.733 |
| Built | 98 / 132 | 74.2% | 86.0% | 0.797 |

## Evidence and limitations

We used Brown et al., [Dynamic World Test Tiles](https://doi.org/10.5281/zenodo.4766508), CC BY 4.0, and modified Copernicus Sentinel-2 L2A imagery via Microsoft Planetary Computer. See the [annotation protocol](https://doi.org/10.1038/s41597-022-01307-4). The reference is the named **lulc** expert consensus band. The separate **label** model band was never used. Consensus can include a single opinion where other experts abstain. These annotations are independent visual interpretations, not field surveys.

The [site manifest](india_sites.csv) includes the 21 archive centres within the India polygon of [Natural Earth 1:10m](https://github.com/datasets/geo-countries) using the outer rings, December 2018 to October 2019. The boundary is used only to select sample centres. The Sentinel-2 sensing timestamp and MGRS tile match each metadata entry. Reprocessing versions may differ. Each 512 × 512 annotation grid was aligned to 10 m RGB and scene classification data. The same reflectance conversion, validity classes (4, 5, 6) and invalid-pixel fill as the app were used on single dates. The compare tab uses joint validity for two dates.

Of 1,344 non-overlapping 64 × 64 tiles, 353 had under 90% valid imagery, 333 lacked a strict expert majority on valid pixels covering more than half the **whole** tile and six had unsupported dominant labels. Unmarked pixels never vote. The 652 remaining tiles span 20 sites and 18 source scenes. No selection used model predictions. One site in southern Karnataka (77.3214 E, 12.3270 N) yielded zero eligible tiles. Bengaluru city and temporal changes remain unvalidated.

| Expert code | Group | Accepted original top prediction |
|---|---|---|
| 1 | Water | River, SeaLake |
| 2 | Trees | Forest |
| 5 | Crops | AnnualCrop, PermanentCrop |
| 7 | Built | Residential, Industrial, Highway |

Grouping approximates related categories. A tree plantation may be annotated differently under the two classification systems. The original winner is mapped **after** prediction. Pasture and HerbaceousVegetation count as errors for these references (174 tiles). No probabilities were redistributed. Macro-F1 averages the four supported reference groups. Precision is conditional on this restricted set.

A 10,000-draw scene bootstrap (seed 42) gave a 95% interval of **51.8–74.2%** for tile agreement. Each draw resamples 18 scenes with replacement and retains all scored tiles within each sampled scene. This illustrates variation between scenes, without correcting for sample selection, geography, class balance or annotation uncertainty. Even among the 335 tiles scoring at least 0.90 for the original winning label, only 243 matched the broad reference. Review high-score predictions too.

## Reproduce

Use the development environment from the README and run from the repository root.

```bash
python -m src.india_data
python -m src.india_eval
```

The first command retrieves only selected ZIP members (CRC checked) and image windows into ignored data/india. The second verifies the deployed SHA-256 against reports/test.json, then writes [metrics](india.json) and the [audit table](india_tiles.csv). Grid rows and columns are zero-based from the northwest. Every candidate includes an RGB hash after masking. To audit without downloads use section 8 of the [learning notebook](../Learn_TerraWatch.ipynb). Future India-specific tuning requires separate new test locations.
