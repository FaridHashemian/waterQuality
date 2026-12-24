# Sequoyah Creek drone water quality

Code to inventory the July 2025 DJI Mavic 3M data, look at how labels and pixels
are distributed, and engineer image features per sample point (W1 to W15) for
predicting turbidity, nitrate and potassium.

No data lives in this repo. The scripts look for the data next to the repo:

```
<parent folder>\
    WaterQuality\     data (vedmani\WaterQ_July1\W1..W15 and the label workbooks)
    waterQuality\     this repo (any folder name works)
```

On Windows two sibling folders cannot differ only by letter case, so if your clone and
the data clash, either name the clone something else (for example `waterQuality-code`),
or set the data path yourself. The data folder is found in this order:
`--data-root` on the command line, then the `WQ_DATA_ROOT` environment variable, then
`WaterQuality` next to the repo, then the repo folder itself (if the data was copied in;
`.gitignore` keeps it out of git). Outputs always go to `<repo>\outputs\`.

### Setup on Windows with an NVIDIA GPU (conda environment `wq`)

```powershell
conda create -n wq python=3.11 -y
conda activate wq
# 1) PyTorch with CUDA first. Plain "pip install torch" on Windows gives a CPU-only build.
#    Pick the line for your driver at https://pytorch.org/get-started/locally/ , e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) everything else
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If `wq` is a venv instead: `python -m venv wq` then `wq\Scripts\activate`, and the same pip lines.

DINOv3 weights on Hugging Face are gated. Before step 3, open
https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m, accept the licence,
and run `hf auth login` (older versions: `huggingface-cli login`) once. Until access is
granted, step 3 skips DINOv3 and `--backbones resnet50 dinov2` gives a stand-in.

### Run

From the repo folder, with `wq` active:

```powershell
# optional, only if the data is not in ..\WaterQuality
$env:WQ_DATA_ROOT = "D:\path\to\WaterQuality"

python scripts\01_explore_data.py
python scripts\02_build_features.py --quicklook
python scripts\03_extract_embeddings.py
python scripts\04_finetune_cnn.py
python scripts\05_compare_models.py
python scripts\06_small_data_model.py
python scripts\07_few_label_vision.py
```

Or run all seven in order with `powershell -ExecutionPolicy Bypass -File run_all.ps1`.
Each script prints the data folder it found and the device (`cuda` on the GPU machine).
On a Mac or Linux the same commands work with `/` instead of `\`.

## Layout

| File | What it does |
|---|---|
| `wq/config.py` | data-folder discovery, output folder, band names, constants |
| `run_all.ps1` | runs steps 1 to 7 in order on Windows, stops at the first error |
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
| `wq/smalldata.py` | label noise from lab replicates, fixed ridge, best-of-family permutation test |
| `scripts/06_small_data_model.py` | a few models fixed in advance, with a pass/fail check |
| `scripts/07_few_label_vision.py` | two few-label recipes on the DINO embeddings, with the same kind of check |
| `wq/lighting.py` | JPG lighting correction tied to the calibrated bands, glint removal |
| `scripts/08_tiles32.py` | 32 water tiles per photo: raw, light-corrected, calibrated bands |
| `scripts/09_embed_many.py` | about 20 pretrained vision models applied to every tile |
| `wq/manyheads.py` | 11 prediction heads, scored with whole points held out |
| `scripts/10_compare_many.py` | leaderboard, and the best score luck gives on shuffled lab values |
| `wq/finetune.py` | LoRA fine-tuning of a vision transformer on clips cut on the GPU |
| `scripts/11_dinov2_clips.py` | DINOv2 trained on about 200 clips per photo, scored on new points and on a random split |
| `run_tiles.ps1` | runs steps 8 to 10 on Windows |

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

## Small-data models (step 6)

Step 6 needs only step 2's features and no GPU. It measures how far the two lab replicates
of each point disagree (which caps the R2 any model can reach), scores three small image
models chosen in advance, and saves a model only if it beats guessing the average on
held-out points with a permutation p-value below 0.05. It also scores one model with a
random capture split on shuffled labels, to show how much that kind of split leaks.

## Few-label vision recipes (step 7)

Step 7 needs step 3's DINO embeddings and no GPU. It tests two recipes chosen from the
vision literature before seeing any result: 5 principal components plus ridge, and the 3
embedding directions that repeat best across captures of the same point plus ridge. The
threshold is stricter than step 6 because it covers all three targets. Please do not add
more recipes until one passes: with 15 points one eventually will by luck.

## Many models on 32 tiles (steps 8 to 10)

`powershell -ExecutionPolicy Bypass -File run_tiles.ps1` runs all three; every step saves its
progress, so run it again after an interruption. Step 8 cuts the 32 water tiles nearest to
the sample point (3.6 m each, no overlap unless there is too little water within 20 m) in
three versions, so the effect of the lighting correction can be read from the report.
Step 9 runs the pretrained models listed by `--list`; a model that cannot be downloaded is
skipped. Step 10 combines every embedding with 11 heads and repeats the whole search on
500 sets of shuffled lab values. More tiles do not add lab values, so tiles of one point are
never split between training and test, and scores use one prediction per point.

## DINOv2 trained on clips (step 11)

`python scripts/11_dinov2_clips.py` reads the photos directly, so it does not need steps 8 to 10. It cuts about
200 overlapping clips per photo and trains DINOv2 on them. The report puts two scores side
by side: whole points held out (how it does on new water) and a random split of clips, on
real and on shuffled lab values. A high score on shuffled values shows that a random split
rewards recognising the point. Every training is saved, so rerun the command to continue.

## Known limits

- The 2024 waypoint folders are not used: judging by image GPS, only waypoint 5
  has frames over its listed coordinates, and that round has no nitrate or potassium labels.

- Reflectance scale is relative; without a calibration panel, compare shots, not absolute values.
- The point projection assumes nadir view and flat water at take-off height.
- RE and NIR saturate on bright land/glint pixels; these are masked, not corrected.
