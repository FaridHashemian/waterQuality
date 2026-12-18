# Sequoyah Creek drone water quality

Code to inventory the July 2025 DJI Mavic 3M data, look at how labels and pixels
are distributed, and engineer image features per sample point (W1 to W15) for
predicting turbidity, nitrate and potassium.

No data lives in this repo. Point the scripts at the WaterQuality folder.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_explore_data.py   --data-root /Users/farid/Downloads/WaterQuality
python scripts/02_build_features.py --data-root /Users/farid/Downloads/WaterQuality --quicklook
python scripts/03_extract_embeddings.py --data-root /Users/farid/Downloads/WaterQuality
python scripts/04_finetune_cnn.py       --data-root /Users/farid/Downloads/WaterQuality
python scripts/05_compare_models.py     --data-root /Users/farid/Downloads/WaterQuality
```

DINOv3 weights on Hugging Face are gated. Before step 3, open
https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m, accept the licence,
and run `huggingface-cli login` once. Until access is granted, step 3 skips DINOv3
and `--backbones resnet50 dinov2` gives a stand-in.

Outputs go to `outputs/` (git-ignored).

## Layout

| File | What it does |
|---|---|
| `wq/config.py` | paths, band names, constants |
| `wq/metadata.py` | parse file names and DJI XMP; group 5 files into one capture |
| `wq/labels.py` | lab replicates, censored values (`<1`, `>12`), 18-band handheld spectra, point GPS |
| `wq/radiometry.py` | raw DN to reflectance estimate (black level, vignetting, gain/exposure, sunlight sensor) |
| `wq/geometry.py` | where a sample point's lat/lon falls in an image |
| `wq/features.py` | band alignment, water mask, window features, RGB features, quick-look |
| `scripts/01_explore_data.py` | counts and distributions report |
| `scripts/02_build_features.py` | feature tables per capture and per point, correlation with labels |
| `wq/tiles.py` | 224 px RGB water tiles within 10 m of each sample point |
| `wq/evaluation.py` | leave-one-point-out CV, metrics, bootstrap CIs, permutation test |
| `scripts/03_extract_embeddings.py` | tiles + frozen ResNet-50 and DINOv3 embeddings |
| `scripts/04_finetune_cnn.py` | ResNet-18/50 fine-tuned end to end, one model per held-out point |
| `scripts/05_compare_models.py` | every model on the same folds; metrics table and plots |

## The pipeline in 10 steps

1. **Inventory files.** Every `W*/DJI_<stamp>_<idx>_<kind>` file is listed. The 4-digit
   index groups the RGB JPG and the 4 band TIFs of one trigger; the stamp in the name is
   UTC+8 and can differ by 1 s between JPG and TIF, so it is not used for grouping.
2. **Read metadata.** Each file's XMP gives UTC time, GPS, altitude, heading, gain,
   exposure, sunlight-sensor irradiance, black level and vignetting coefficients.
3. **Load labels.** Both lab replicates per point, with censored values kept as a flag
   (below-detection set to half the limit, above-range set to the limit), their mean and
   their difference. Point position is the median handheld GPS fix.
4. **Explore** (`01_explore_data.py`). Files and captures per point, acquisition settings
   over time, label histograms and replicate spread, handheld spectra, raw and calibrated
   pixel histograms, saturation per band.
5. **Radiometric calibration.** DN minus black level 3200, vignetting polynomial,
   divide by gain x exposure, multiply by SensorGainAdjustment, divide by DLS irradiance.
   Shots become comparable; absolute reflectance is not verified (no panel images).
6. **Band alignment.** R, RE and NIR are shifted onto G by phase correlation of edge
   images (the cameras are offset by tens of pixels). Low-quality matches are not applied.
7. **Water mask.** NDWI = (G - NIR)/(G + NIR) > 0, minus tree shadows (G below 0.7 x
   typical water), eroded 1.5 m away from banks and docks. Saturated pixels are excluded.
8. **Locate the sample point.** Lat/lon to pixel with a flat-ground nadir camera model
   (GSD = height / focal length, about 5.5 cm for MS). Check this in the quick-looks.
9. **Window features.** Water pixels within 2.5, 5 and 10 m of the point, plus the whole
   frame: per-band mean, median, std, percentiles, IQR, CV; ratios R/G, NIR/R, RE/R;
   indices NDTI, NDCI, NDVI, NDWI, NDRE; RGB colour, chromaticity and HSV in the same
   ground window; acquisition metadata for QC.
10. **Aggregate per point.** Median over captures where the point is on water, joined
    with labels, then Spearman correlation with each target. With 15 points this is a
    screening step only; model selection must use leave-one-point-out CV.

## Model comparison (steps 3 to 5)

All models are scored the same way: leave-one-point-out over the 15 points. Every
row (capture or tile) carries its point_id, a fold holds out all rows of one point,
hyperparameters are tuned only on the 14 training points (inner grouped CV), and the
point's prediction is the mean over its rows. Metrics are computed on the 15
point-level predictions: RMSE, MSE, MAE, out-of-sample R2, RMSE/SD, bias, Pearson r,
Spearman rho, bootstrap 95% CIs over points, and a permutation p-value.

| Family | Models |
|---|---|
| Baseline | mean of training points |
| Linear | simple linear regression on red band, on R/G, on the best single feature (chosen inside the fold); ridge on 12 expert features and on all features; PLS |
| ML | random forest, gradient boosting, SVR, Gaussian process |
| Deep learning | frozen ResNet-50 embeddings + ridge / SVR; ResNet-18 fine-tuned end to end |
| DINOv3 | frozen DINOv3 embeddings (CLS + mean patch) + ridge (linear probe), k-NN (DINO's evaluation), SVR |

Useful options for `05_compare_models.py`: `--exclude-points 15` (turbidity "<1") or
`12` (potassium ">12") for sensitivity runs, `--log-target`, `--n-perm` and
`--n-perm-slow` for the permutation test.

## Known limits

- Reflectance scale is relative; without a calibration panel, compare shots, not absolute values.
- The point projection assumes nadir view and flat water at take-off height.
- RE and NIR saturate on bright land/glint pixels; these are masked, not corrected.
