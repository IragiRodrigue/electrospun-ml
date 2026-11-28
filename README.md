# ElectroSpinML — one retained dataset

Reproducible code, data and application for **Machine Learning-Guided Electrospinning Process Design for Biodegradable Polymers Using Hansen Solubility Parameter-Based Polymer-Solvent Descriptors**. Authors: Iragi Rodrigue Maheshe, Kyoungin Kang and Chan Hee Park. Correspondence: biochan@jbnu.ac.kr.

## Current scope

The paper presents **one retained source dataset of 236 observations**, **24 common inputs** and three train–test ratios: **80/20, 70/30 and 75/25**. The seven regressors are **ETR, HGB, RF, GB, GB Huber, ADA and XGB**. SVR and KRR are excluded. This gives 21 fixed-parameter regression comparisons.

Classification now uses this **same N236 source file**: 231 eligible bead labels (61 positives; four missing labels and one code 9 excluded) and 236 diameter-regime labels (21 positives at ≥1,000 nm). Different eligibility counts are missing-label handling within one source dataset, not different datasets. GB and SVC were evaluated again on these records; earlier N258 classifier scores must not be attributed to N236.

The prepared full 343-record source file is retained solely to audit how the selected N236 records were obtained. It is not an additional presented benchmark dataset. The current paper does not compare N236 with N252 or the full source cohort. Earlier exploratory files remain accessible through repository history.

## Interpretation

Historical sample selection used observed diameter dispersion and preliminary ETR residuals before splitting. Earlier global preparation and feature exploration also preceded the current evaluations. The results are therefore conditional on the selected data; random splits and nested tuning do not establish independent prospective validation.

ETR N236 test R² is 0.9277, 0.9026 and 0.9229 across the three ratios. Its 80/20 test MAE is 106.9 nm, while OOF R² is 0.6456. All split-specific scores, including unfavorable CV and search results, remain in the result tables. No acceptance, prospective accuracy or experimentally verified candidate recipe is claimed.

## Install and verify

Use Python 3.12 and the package versions in `requirements.txt`; saved pipelines require a compatible scikit-learn environment.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python 03_Code/verify_revision.py
python -m unittest discover -s 03_Code/optimization -p test_protocol.py
```

## Reproduce

```sh
python 03_Code/reproduce_study.py
python 03_Code/audit_curation.py
python 03_Code/make_figures.py
```

The benchmark recreates the 21 fixed comparisons, OOF/test/train predictions and seven deployment assets, then checks agreement with the archived reference to an absolute tolerance of 1e-7. The lineage audit reproduces N236 membership and preserves source row identities.

Fixed regression uses five quantile strata for the row holdout and five shuffled stratified folds within TRAIN. Pipelines fit imputation and scaling within each fold and learn log1p diameter. Nested regression sensitivity uses shuffled KFold; its CV is not a paired estimate of improvement over the fixed protocol.

Reproduce the 60-trial, five-outer-fold, three-inner-fold classifier search on N236:

```sh
python 03_Code/optimization/optimize.py --task classification --clf-models GB,SVC --test-sizes 0.20,0.30,0.25 --trials 60 --outer-folds 5 --inner-folds 3 --device cpu --jobs 4 --output 04_Results/optimization_rerun
```

The archived completed run is in `04_Results/Classification_N236_Final`. F1 is the positive-class selection objective. SVC ROC-AUC uses a decision margin; GB probability calibration was not established. Search does not nest the preceding cohort or input selection.

## Application

```sh
python 05_Application/server.py --port 8037
```

Open http://127.0.0.1:8037. Eight numeric recipe settings plus polymer/solvent identities generate the same 24 descriptors. The deployed diameter models use only the 188 TRAIN records of the N236 80/20 partition. Classifiers use their separate eligible-label TRAIN partitions from that same source file.

The 24-input dictionary supplies abbreviations, full definitions and units. Total concentration and mixture fractions are retained; individual polymer concentrations are not direct predictors. Nominal solvent viscosity is not measured solution viscosity, and PCHG/HBD are formulation proxies. Nearest-training distance is descriptive, not a prediction interval. Candidate target deviation is agreement with a surrogate prediction, not a measured fabrication error.

## Contents and provenance

- `06_Data`: the retained N236 spreadsheet and source files needed for lineage auditing.
- `03_Code`: the fixed benchmark, descriptor definitions, audit, figures and nested search implementation.
- `04_Results`: the 21 fixed comparisons, 21 regression search sensitivity cases, 12 current classifier cases, predictions, partitions and fitted assets.
- `02_Figures`: separate vector PDF plots and raster figures at 300 dpi or higher.
- `05_Application`: local research interface.

These are archived prepared PCL, gelatin and blend laboratory records. Uniform per-record diameter-measurement counts and uncertainty estimates are not available. Original photographs and SEM panels are illustrative laboratory images, not experiments validating generated recipes.

This repository accompanies a manuscript prepared for submission and does not imply journal acceptance. See `CITATION.cff` and `PUBLISH_ZENODO.md` for attribution and version archiving. A Zenodo DOI has not yet been assigned. No specific grant funding or competing interests were declared. AI tools assisted code and language preparation; interpretation and submission remain the authors’ responsibility. See `RIGHTS.md` before assigning reuse licenses.


## Publication figures and interpretation

The updated figures preserve the laboratory setup and SEM panels. Run `python 03_Code/make_publication_figures.py` to regenerate the experimental/modeling workflow, inverse-design workflow and measured-result plots. The workflow diameter histogram is schematic. Training/test bars are single-partition values without confidence intervals; pooled OOF comparisons remain in Figure S4 and the result tables. Optional Tree SHAP reproduction requires `pip install -r requirements-interpretation.txt` before `python 03_Code/compute_manuscript_interpretation.py`.


## Current manuscript figures

The canonical export is `02_Figures/Publication_Final` (Figures 1–12). `python 03_Code/make_flowcharts_hsp.py` generates the main workflow (2), the calculated Hansen diagram (3), the inverse-design decision flowchart (4), and exports the remaining figures under the corresponding numbering. HSP coordinates use the nominal project property table and an observed PCL/chloroform/DMF recipe; the interaction radius R0 is unavailable, so no solubility sphere is fitted. `04_Results/HSP_figure_example.json` records the exact calculation.
