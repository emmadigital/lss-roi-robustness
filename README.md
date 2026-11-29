# ROI placement robustness of automated lumbar spinal stenosis grading

Code for the thesis *Comparative Assistive Diagnostic AI Models for Lumbar Spine Stenosis:
The Cost of the Bounding Box*. Each numbered script is one step; run them in order.

## 1. Get the dataset (RSNA 2024 LumbarDISC)

1. Create a free Kaggle account, open the competition page and click **Join Competition**
   to accept the rules (non-commercial research use, no redistribution):
   https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification
2. Check the download size on the **Data** tab and make sure you have room for it plus
   about 10 GB of working files.
3. Download either with **Download All** on the Data tab, or with the Kaggle command line
   (create an API token under Kaggle > Settings > API first):
   ```bash
   pip install kaggle
   kaggle competitions download -c rsna-2024-lumbar-spine-degenerative-classification -p ~/data
   unzip ~/data/rsna-2024-lumbar-spine-degenerative-classification.zip -d ~/data/rsna2024
   ```
4. You should now have:
   ```
   ~/data/rsna2024/train.csv                       grades per study (25 columns)
   ~/data/rsna2024/train_label_coordinates.csv     expert (x, y) per condition x level
   ~/data/rsna2024/train_series_descriptions.csv   Sagittal T1 / Sagittal T2/STIR / Axial T2
   ~/data/rsna2024/train_images/<study>/<series>/<instance>.dcm
   ```

Only the training studies in the Kaggle download have grades (the competition test labels
are hidden), so your usable set is the labelled training studies, fewer than the 2,697 patients
in the full LumbarDISC description. Report the number that 01_build_index.py prints. A
mirror is listed on the AWS Open Data registry
(https://registry.opendata.aws/rsna-lumbar-spine-degenerative-classification-dataset/), but
use the Kaggle route so the competition rules you accepted cover your use.

## 2. Set up the environment (once)

```bash
cd lss-roi-robustness
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python 00_check_env.py          # device = mps, and pretrained ConvNeXt/MaxViT load at 64x64
```

## 3. Run the pipeline

Paths below assume data in `~/data/rsna2024` and working files in `~/lss-work`.

| Step | Command | What you get |
|---|---|---|
| 1 | `python 01_build_index.py --data-root ~/data/rsna2024 --work ~/lss-work` | `index.csv`: one ROI per study x condition x level, study-level 70/15/15 split; prints counts per condition and grade |
| 2 | `python 02_extract_crops.py --data-root ~/data/rsna2024 --work ~/lss-work` | 64x64 crops per condition and `qc_*.png` sheets. **Open them** and check the crops sit on the right anatomy |
| 3a | `python 03_train.py --work ~/lss-work --pilot` | seconds per epoch for each architecture and a projected total. Use it to set `TRAIN_SEEDS` in `config.py` |
| 3b | `python 03_train.py --work ~/lss-work` | one model per architecture x condition x seed in `models/`. Resumable: re-run to continue. If memory runs out, add `--micro-batch 32` |
| — | **Freeze the analysis plan** (see below) | |
| 4 | `python 04_perturb_predict.py --data-root ~/data/rsna2024 --work ~/lss-work` | `results/predictions.csv.gz`: every test ROI x 21 perturbation conditions x model |
| 5 | `python 05_analyze.py --work ~/lss-work` | `metrics_summary.csv` (mean, SD across seeds, patient-level bootstrap 95% CIs), `metrics_by_level.csv`, `safe_budget.csv` and `safe_budget_detail.csv` (both margins) |
| 6 | `python 06_figures.py --work ~/lss-work` | the five planned figures as PNG and PDF in `results/figures/` |
| 7 | `python 07_grade_check.py --work ~/lss-work` | descriptive, added after step 5: per-grade recall and over-call vs miss split (`results/grade_check.csv`) |
| 8 | `python 08_geometry_check.py --data-root ~/data/rsna2024 --work ~/lss-work` | descriptive, added after step 5: grade counts per split, axial orientation, crop size and slice spacing in mm (`results/geometry_check.txt`, `results/geometry_by_study.csv`) |
| 11 | `python 11_demo.py --data-root ~/data/rsna2024 --work ~/lss-work --pause` | defence demo only, no new numbers: grades one test ROI with the expert box, 2 mm, 5 mm and one slice off (example selected to illustrate, then put in context with the test-set stability), prints the safe-limit table from step 5, and runs a prototype `check_box()`. The figure in `demo/` shows an RSNA image: do not share |
| 12 | `python 12_simulate_check.py --work ~/lss-work --all-conditions` | EXPLORATORY, defence only: simulated safety gate with the published slice-error mix (`results/check_simulation.csv`) |
| 13 | `python 13_demo_check.py --data-root ~/data/rsna2024 --work ~/lss-work --condition left_subarticular_stenosis --pause` | defence demo only: one case without and with the safety gate. RSNA image: do not share |
| 14 | `python 14_thesis_figures.py --results records/results --out figs_thesis` | thesis Figures 1.1, 3.1, 4.1, 4.3, 4.7, 4.8, 4.9 from the aggregate tables (no RSNA data needed) |
| 15 | `OUTDIR=figs_thesis python 15_diagrams.py` | explanatory diagrams, Figures 3.2, 3.3, 5.1, 6.1 (no data; uses `synth_crop.py` for the schematic crop) |

### Freeze before step 4

`config.py` holds every choice examiners will ask about: the crop, the model settings, the
seeds, the perturbation grid and the benchmark. Before step 4:

```bash
git init && git add . && git commit -m "Analysis plan frozen" && git tag plan-frozen
```

Step 4 also writes `results/frozen_config.json` with a hash of `config.py`, so you can show
which version produced the results.

## 4. Open items in `config.py`

- `TRAIN_SEEDS`: set from the timing pilot (step 3a).
- ~~`BENCHMARK_QWK`~~ Resolved by protocol amendment (31 Oct 2026, before step 5): the safe
  budget is relative to each model's own unperturbed QWK, with `SAFE_QWK_DROP = 0.10` (primary)
  and `SAFE_QWK_DROP_SENSITIVITY = 0.05`. The rule is written out in `config.py`.
- ~~`TRANSLATION_MM`, `SCALE_FACTORS`~~ Justified: no published distribution of in-plane
  localizer error was found, so the levels were fixed a priori to span a small, medium and
  large error relative to the crop (shifts of ±2, ±5, ±10 mm; scale 0.8–1.2, i.e. ±10% and
  ±20% of crop width). Slice offsets (±1, ±2) follow the first-place RSNA 2024 solution.
  See the accompanying manuscript, Table II.

## 5. Methods notes to report in the thesis

- **Settings source.** Per-condition model settings (variant, learning rate, weight decay,
  head depth, hidden width, dropout, activation) are the configurations selected by Trînc et
  al. (2026) and published with their code. Cite the paper. Their repository has no licence
  file, so this code is written independently and does not copy theirs.
- **Deviations from Trînc et al.**
  - Checkpoints selected on validation **QWK**, not accuracy (`EARLY_STOP_METRIC`): in pilot runs,
    accuracy after one epoch equalled the normal/mild share (0.880 vs 0.877 spinal canal; 0.779 vs
    0.778 left foraminal), so accuracy-based selection can keep models that never predict "severe".
    Each epoch logs accuracy, QWK and per-grade recall to the model's `.json`.
  - Learning-rate warm-up (2 epochs, linear) and gradient clipping (norm 1.0) for both architectures,
    with Trînc's learning rates as the peak (`WARMUP_EPOCHS`, `GRAD_CLIP_NORM`). Reason: in the first
    full run (v1, 30 Oct 2026), 21 of 25 ConvNeXt runs collapsed to predicting normal/mild only.
    Keep the v1 `.json` logs as evidence.
  - **Collapse rule** (`COLLAPSE_ZERO_QWK_EPOCHS`): a run whose validation QWK is 0 in 3 or more
    epochs after warm-up is moved to `models/collapsed/`, logged in `models/collapse_log.csv`, and
    replaced with the next seed under identical settings until each model has 5 valid runs per
    condition. Report the collapse counts. Fixed before any test-set prediction.
  - One fixed study-level split (`SPLIT_SEED`), with variation from training seeds. They used five split seeds.
  - One coordinate kept per study x condition x level.
  - Out-of-image areas zero-padded rather than the crop clipped (`PAD_OUT_OF_BOUNDS`), so the field of view stays constant under shifts.
  - Models built with `timm` (ConvNeXt-Small; MaxViT at 64x64 with resized position tables).
  - `head_depth` read as the number of linear layers including the output layer.
  - AMP off by default on MPS.
- **No geometric augmentation** in training, so you measure a model that was never taught to
  tolerate ROI shifts. The Kaggle first-place solution did use coordinate-shift augmentation.
- **Slice offsets** move along the series' sorted instance numbers. Offsets that run off the
  end of a series are dropped from both the perturbed and the unperturbed side.
- **Shifts** are converted from mm to pixels with each slice's DICOM `PixelSpacing`
  (row spacing for y, column spacing for x).
- If you use `--micro-batch`, MaxViT's BatchNorm statistics are computed on micro-batches.
  Report the value (it is saved in each model's `.json`).

## 6. Test on fake data first (optional, 10 minutes)

```bash
python tests/make_synthetic_rsna.py --out /tmp/fake_rsna --studies 40
python 01_build_index.py --data-root /tmp/fake_rsna --work /tmp/fake_work
python 02_extract_crops.py --data-root /tmp/fake_rsna --work /tmp/fake_work
python 03_train.py --work /tmp/fake_work --seeds 1 2 --epochs 2 --no-pretrained
python 04_perturb_predict.py --data-root /tmp/fake_rsna --work /tmp/fake_work
python 05_analyze.py --work /tmp/fake_work && python 06_figures.py --work /tmp/fake_work
```

The fake images are noise with a disc whose size encodes the grade. The numbers mean nothing;
this only shows that every step runs.

## 7. Record of decisions and runs

Every decision that changes what the analysis means is in git with a date. In order:

| Date | Commit / tag | What |
|---|---|---|
| 30 Oct 2026 | (v1 run, logs in `models_v1_collapsed/`) | First training run: 21 of 25 ConvNeXt runs collapsed to normal/mild |
| 31 Oct 2026 | config.py | Warm-up (2 epochs) + gradient clipping (1.0); QWK checkpoint selection; collapse rule (QWK = 0 in >= 3 post-warm-up epochs, replace with next seed) |
| 31 Oct 2026 | `00019f3`, tag `plan-frozen-2026-10-31` | Analysis plan frozen after training, before any test-set prediction |
| 31 Oct 2026 | `65f4abc` | `records/frozen_config.json` (config hash, seeds used) and `records/collapse_log.csv` from step 4 |
| 31 Oct 2026 | `76d1f8c` | Protocol amendment, before step 5: safe budget = QWK drop <= 0.10 (sensitivity 0.05) vs each model's own unperturbed QWK, replacing the external inter-reader benchmark |
| 31 Oct 2026 | `3a259a9`, `ba148dd` | Figure presentation only (labels, footnotes); no numbers changed |
| 31 Oct 2026 | `a322a5b` | Step 7, descriptive per-grade check, added after step 5 |
| 31 Oct 2026 | this commit | Step 8, descriptive geometry check, added after step 5 |
| 29 Nov 2026 | this commit | README only: justification for shift and scale levels recorded; no code or numbers changed |

Steps 7 and 8 are descriptive and were added after the planned analysis; report them as such.
Outputs in `results/` contain only aggregate numbers except `predictions.csv.gz` and
`test_crops_*.npz`, which hold RSNA-derived labels or images and must not be shared or committed.
