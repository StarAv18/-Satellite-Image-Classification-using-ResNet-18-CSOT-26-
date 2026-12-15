# India v1 · four-group classifier

TerraWatch defaults to India v1 for Classify and uses it for Bengaluru comparisons. Select EuroSAT to retain all ten original labels. India v1 always chooses water, trees, crops or built-up land. Avoid applying it to snow, scrub, bare ground, grassland, clouds or unrecognizable imagery. It cannot identify those as separate classes.

## Results on the same 652 expert-labeled tiles

| Method | Matches | Agreement |
|---|---:|---:|
| Original EuroSAT winner mapped after prediction | 412 | 63.19% |
| Original scores pooled into the four supported groups | 546 | 83.74% |
| India v1 | 577 | 88.50% |

The middle row is the closer comparison. Sum probabilities within each [group](INDIA.md), drop Pasture and HerbaceousVegetation, normalize and choose the winning group. That alone recovers many errors. India v1 adds 31 matches, **4.75 percentage points**, over this baseline. Log loss decreases from 0.514 to 0.388. The paired 95% scene bootstrap interval for the gain spans −6.7 to +15.2 points, so the improvement may not generalize. We resampled all 18 source scenes with replacement 10,000 times (seed 42), retaining all their tiles. The corresponding interval for regional agreement is 78.8–95.3%.

| Expert reference | Correct | Precision | Recall |
|---|---:|---:|---:|
| Water | 65 / 66 | 97.0% | 98.5% |
| Trees | 176 / 179 | 76.9% | 98.3% |
| Crops | 228 / 275 | 92.7% | 82.9% |
| Built | 108 / 132 | 100% | 81.8% |

Macro-F1 was 0.903. The largest error was crops classified as trees on 47 tiles. Scores of at least 90% covered 530 tiles, of which 497 agreed (93.8%). Below that threshold, 80 of 122 agreed (65.6%). The UI highlights these lower scores without excluding them from results. A high score is not a guarantee.

The [expert sample](INDIA.md) comprises 2018–19 imagery from 20 locations, using Brown et al. [Dynamic World Test Tiles](https://doi.org/10.5281/zenodo.4766508), CC BY 4.0. Its earlier results motivated this work, so this is a reused benchmark, not a blind new test. Expert labels never fit the model, select epochs or calibrate scores. There is no national, city-specific or temporal change accuracy claim. Two flagged pairs in the [Bengaluru example](regional_bengaluru.pdf) both have a lower score on one date. Neither establishes physical change.

## Training and reproducibility

We chose 76 locations to span Indian urban, agricultural, wooded and water scenes. Downloaded January–March 2021 Sentinel-2 L2A scenes via Microsoft Planetary Computer, then aligned [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) labels on a shared 10 m grid. These automated labels contain errors and may differ from seasonal conditions. Each 64 × 64 patch needs at least 90% usable pixels and one supported label on more than 55% of all pixels. Codes 80, 10, 40 and 50 map to water, trees, crops and built-up. Centre distances from the expert sites were at least 76.88 km (rounded). The [site manifest](regional_sites.csv) lists every scene, split and class count.

The original ResNet-18 encoder stays frozen. Three new classification heads train independently on its pooled features. Each uses batch normalization, dropout, a 128-unit hidden layer and GELU. AdamW minimizes cross-entropy for 25 epochs at 0.001 with batches of 128. Training used 5,674 tiles from 60 sites. Another 1,531 tiles from 16 sites selected each head's best macro-F1 and fitted a temperature of 0.82 on the mean logits. No source scene crosses these splits. Scores can still be overconfident on new areas.

Run from the repository root in the development environment. Retraining replaces release/india.pt and the regional reports. Preserve a copy for comparison. The cached source files and feature tensors reside under data/regional. Use a clean cache if changing the encoder or site list. Archive updates and numerical differences may affect reruns.

```bash
python -m src.regional_data
python -m src.regional_train
python -m src.india_data
python -m src.regional_eval
python -m pytest -q
```

For evaluation only, run the final three commands. [Metrics](regional.json) · [Matched predictions](regional_tiles.csv) · [Learning notebook](../Learn_TerraWatch.ipynb).

Training reference © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0. Satellite images contain modified Copernicus Sentinel data. India examples are validation patches (zero-based row and column 5) from sites 1, 14, 29 and 51.
