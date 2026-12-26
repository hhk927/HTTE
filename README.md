# HTTE for cross-well layer identification

Companion implementation for *Cross-well layer identification from multi-source logging sequences: Heterogeneous ensemble learning and multilevel Shapley interaction analysis*.

HTTE averages four class probabilities from histogram-based gradient boosting (HGB) at the current point and a TCN–Transformer (TT) over a 31-position window. The output classes are L113, L112, L111 and WF, in that order. This repository includes training, evaluation, branch replacement, history controls, first-order attribution and both levels of pairwise interaction analysis.

**Data availability.** The oilfield agreements restrict release of the original logs, interval interpretations and well identifiers. No field measurements, trained field models or point-level field outputs are distributed. The three bundled files, `data/elements.csv`, `data/gamma.csv` and `data/layers.csv`, contain only synthetic data generated independently by `synthetic.py` without using field records. The example checks the implementation. Its numerical results cannot reproduce or validate the findings from 72 field wells. A separate field-data access agreement would be needed to repeat those estimates.

## Run the example

Use a 64-bit Python 3.10 or 3.11 environment. Open a terminal at the root of this repository. On Windows, run the following in Command Prompt.

~~~bat
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest -v test_workflow
python run.py --out results
~~~

On Linux or macOS, replace the first two commands with the following, then run the same pip, test and evaluation commands.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
~~~

The default run uses the bundled inputs and a CPU. No downloads are required after installation. Allow a few GB of disk space for the environment. A machine with 8 GB RAM is a reasonable starting point for the example. The study settings and large field datasets can require considerably more time and memory. CUDA is optional. Install a compatible build of [PyTorch](https://pytorch.org/get-started/locally/) and supply `--device cuda` to use it. CUDA devices with compute capability 8.0 or later use bfloat16 autocasting in the sequence branch. Tree models run on the CPU.

Tests here used Python 3.10.19, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, threadpoolctl 3.6.0, PyTorch 2.10.0.dev20251006+cu128, XGBoost 3.1.2 and CatBoost 1.2.10 on Windows. The requirements files allow compatible public releases. Scores can differ with package versions, devices and numerical precision.

## What a successful run looks like

The seven tests cover alignment, ratios, data counts, CSV/SQLite equivalence, folds and training-only statistics, parameter counts and a known interaction. The terminal shows four folds followed by HGB, TT and HTTE scores. Completion writes `results/run.json`. Choose a new output directory for each run.

| Check | Default example |
|---|---|
| Wells and eligible endpoints | 16 wells, 1,484 points |
| Train / validation / test wells per fold | 9 / 3 / 4 |
| Counts in L113 / L112 / L111 / WF | 165 / 534 / 580 / 205 |
| Input and network | 31 × 53 per window, 405,764 trainable TT parameters |
| Prediction rows | 4,452 across three models |
| Explanations | 4 windows, 1,680 local rows and 420 summary rows |

A CPU demonstration in the test environment gave HTTE Macro-F1 0.6573. This value is an example, not a pass criterion. Do not use these simulated results to rank geological methods.

## Tutorials

### 1. Run window and model comparisons

~~~sh
python run.py --protocol windows --out results_windows
python -m pip install -r requirements-comparisons.txt
python run.py --protocol all --out results_all
~~~

`windows` adds flattened HGB, lengths 1, 5 and 15 and the shuffled 31-position TT. The primary TT already uses length 31. `replacements` adds DT, RF, XGBoost, CatBoost, TCN, Transformer, BiGRU, BiLSTM, deeper TCN and deeper Transformer controls with their corresponding equal-weight ensembles. `all` runs both sets. XGBoost and CatBoost are required only for `replacements` and `all`.

### 2. Generate or change the synthetic database

~~~sh
python synthetic.py --out examples_generated --wells 16 --seed 7103 --sqlite
python run.py --input examples_generated/synthetic.sqlite --out results_sqlite
~~~

This regenerates the CSVs and an equivalent SQLite database. The generator uses artificial layer boundaries, correlated responses, well effects, measurement noise, unequal sampling intervals, gaps, duplicate depths and some missing values. It reads no private data. The percentages are illustrative, with no implied mineral mass balance. SQLite tables have the same names and columns as the CSVs. The database is opened read-only.

### 3. Use study settings

~~~sh
python run.py --mode study --protocol primary --explain quick --out results_primary
python run.py --mode study --protocol windows --explain off --out results_ten
python run.py --mode study --protocol all --device cuda --explain full --out results_study
~~~

Run the last command only with the optional requirements installed and a suitable CUDA device, or omit the device option to use CPU. The full interpretation workload is substantial. One explained window requires 85,504 hybrid inputs at the full budget, evaluated in batches of at most 512. Begin with the quick path.

| Option | Choices and behavior |
|---|---|
| `--input` | Directory of three CSVs or one .sqlite file. Defaults to `data/` beside the code. |
| `--out` | New or empty results directory. Existing results are never overwritten. |
| `--mode demo` | Default. Seed 2026, four boosting rounds for HGB, two neural epochs of at most two batches each, batch size 64, small comparison grids, 100 bootstrap draws. |
| `--mode study` | HGB 200 rounds, up to 40 epochs, batch size 512, validation early stopping and 5,000 bootstrap draws. The input remains synthetic unless changed. |
| `--protocol` | primary (default), windows, replacements, all. Study mode uses 2026 for primary, 2026–2030 for branch replacement and 2026–2035 for TT window experiments. |
| `--explain` | quick (demo default), full (study default), off. Explanations always use the primary HTTE at seed 2026. |
| `--draws` | Positive integer overriding the number of paired whole-well replicates. Local curve bands use a separate 500 replicates. |
| `--device` | cpu (default) or cuda. |

### 4. Supply an independent dataset

Keep any restricted material outside the repository and use a separate private output directory. Output tables and run metadata contain well IDs and depth-level results. Use only data you are permitted to process.

| File or table | Required headers | Interpretation |
|---|---|---|
| `elements.csv` | well, md, then the 32 columns below | Cutting XRF concentrations in percent. Optionally include a globally unique non-negative integer row_id at each eligible endpoint. |
| `gamma.csv` | well, md, GR | LWD natural gamma ray in API units. |
| `layers.csv` | well, top_md, bottom_md, label | Reference intervals, inclusive top and exclusive bottom, with the four case-sensitive labels above. |

Measured depths are in metres. Use the same well identifiers across files. XRF column names are case sensitive.

~~~text
Na Mg Al Si P S Cl K Ca Ti V Cr Mn Fe Co Ni Cu As Rb Sr Y Zr Nb Mo Ag Cd In Sn W Pb Th U
~~~

Include at least four wells, at least one valid labeled endpoint per well and all four reference classes in every training split. Full explanations need at least eight training wells per fold. Omit unlabeled intervals. A point in two intervals has no unique label. Such a point may contribute history but cannot serve as a scored endpoint.

## Analysis details

1. Within a well, exclude repeated XRF depths in full. Split at increments greater than the larger of 5 m and five median positive increments. Forward-fill valid elemental measurements within each segment. Remove invalid GR readings, collapse identical duplicates and discard conflicting depths. Use the last valid GR at or above the XRF point in the borehole (MD no greater than XRF MD, difference at most 2 m). An incomplete row breaks the input window. Left padding repeats the earliest valid vector.
2. Add 20 elemental ratios. Divide each numerator by the denominator plus 0.000001, clip to [0, 100] and apply log1p. For each fold, learn the 3rd and 97th GR percentiles and the feature scaler only from distinct records in training windows. The full-well median step defines segmentation, as in the retrospective experiment. This is not a real-time latency evaluation.
3. Shuffle sorted well IDs using seed 20261021. Reserve four test groups and select 20% of each remaining pool, rounded up, for validation. Select neural checkpoints using equal weights on validation Macro-F1 and WF F1. Keep HGB fixed. For replacement trees, validation selects settings once per fold in 2026. In an exact tie remaining after depth and iteration comparisons, the first candidate is retained. Subsequent seeds reuse the settings. Neural initialization follows the original random draw order, including discarded layers that do not participate in prediction.
4. Use the last vector for HGB and 0.65 times the last hidden state plus 0.35 times the sequence mean before layer normalization for TT. Average the two probability vectors. For shuffled inputs, jointly permute all 53 channels of the preceding 30 vectors using seed 20261127 and row_id. Retrain with these same permutations. Generated row IDs depend on input order after sorting and filtering. Exact historical sampling requires matching the original IDs and well identifiers.
5. Pool held-out points for Macro-F1. For equal-well F1, average F1 over reference classes present within each well, then average the well scores. Bootstrap complete wells with paired draws across models and seeds. For the six elemental contrasts take medians of transformed, unstandardized ratios within well and layer, subtract upper from lower, then average across paired wells.
6. For full explanations, choose one endpoint nearest each well–layer median depth. In zero-based folds 1 and 3 add one deterministic selection per combination and deduplicate. Draw one background window from each of eight distinct training wells. Replace omitted units jointly from the same background and average over backgrounds. Concentrations and ratios are separate units. Do not recompute ratios during replacement.
7. Estimate first-order contributions with 32 permutations and their reversals. Evaluate the same 37 prespecified pairs as in Table S7. The study uses 64 subset draws for 20 pairs identified in the original Monte Carlo precision screen and 32 for the other 17. These allocations are frozen. For six groups defined by input type and current versus preceding positions, enumerate all 64 subsets and compute 15 pairwise Shapley interaction indices exactly for this background game. Quick mode uses one explained window per fold, up to two background wells, two permutations plus reversals and two draws per feature pair. It retains all 64 group states.
8. Report average absolute values (A) and signed means (M), weighting wells equally. Study runs with sufficient support also compute local linear trends for four selected pairs using a 60% tricube span and within-fold whole-well resampling. Interactions describe model behavior and do not identify causal processes.

## Output guide

| Files in the output folder | Use |
|---|---|
| `run.json`, `fits.csv`, `endpoints.csv` | Fold assignments, scaling parameters, configurations, package versions, fitted epochs, run-specific timings and left padding. Timing includes initialization and selection where applicable. It is not a deployment benchmark. |
| `predictions.csv`, `metrics_by_seed.csv` | Out-of-fold probabilities and performance. HGB, TT and HTTE at seed 2026 correspond to the main comparison. Accuracy is a percentage. F1 is on the 0–1 scale. |
| `confusion.csv`, `class_metrics.csv`, `well_metrics.csv` | Row counts, row percentages, class precision and recall and within-well scores for seed 2026. |
| `joint_outcomes.csv`, `probability_margins.csv`, `fusion_changes.csv`, `paired_primary.csv` | Joint correctness, reference-class margins, corrections and paired differences. Margin equals reference probability minus the highest competing probability. |
| `metrics_five_seeds.csv`, `metrics_windows.csv`, `paired_windows.csv` | Aggregates over available seeds and paired contrasts. Check n_seeds. Single-seed SDs and unavailable comparisons are blank. |
| `well_layer_medians_*.csv`, `ratio_contrasts.csv` | Logging responses and within-well changes for the available paired layers. Some pairs can be absent from a quick explanation subset. |
| `shapley_local.csv`, `shapley_summary.csv`, `window_medians.csv` | Four outputs per explained window, 53 features, 37 feature pairs, 15 group pairs, ranks and intervals. Feature rows use absolute and signed first-order contributions. Pair rows use interaction indices. |
| `local_trends.csv` | Optional study-only curves when at least 60 explained points and 12 wells are available. Unsupported fits and bands remain blank. |

## License

Copyright (c) 2026 HTTE contributors

SPDX-License-Identifier: GPL-3.0-only

The source code and documentation in this repository are licensed under the GNU General Public License version 3 only (GPL-3.0-only). The bundled synthetic examples are provided under the same license to the extent that copyright applies. See the [LICENSE](LICENSE) file for the full terms.

Third-party dependencies retain their respective licenses. The restricted field data and trained field models are not included in this repository and are not covered by this license.

## Citation

If you use HTTE in academic work, we welcome a citation to the accompanying paper, *Cross-well layer identification from multi-source logging sequences: Heterogeneous ensemble learning and multilevel Shapley interaction analysis*. Citation is voluntary and is not a condition of the license.
