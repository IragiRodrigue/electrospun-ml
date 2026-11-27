# ElectroSpinML

Data, reproducible analysis and local research application for **Physicochemical modeling of electrospun fiber diameter and morphology with transparent dataset selection**.

Authors: Iragi Rodrigue Maheshe, Kyoungin Kang and Chan Hee Park. Correspondence: biochan@jbnu.ac.kr. This repository accompanies a manuscript prepared for submission; it does not imply publication or journal acceptance.

## Scope and interpretation

The retained regression benchmark compares **ETR, HGB, RF, GB, GB Huber, ADA and XGB**, with the same **24 inputs**, on the archived N236 and N252 subsets at 80/20, 70/30 and 75/25. Fixed settings are the primary results. Nested hyperparameter search is a separate sensitivity analysis. GB and SVC morphology classifiers use the same input schema and their recorded nested search.

**The subsets were selected using observed diameter and preliminary ETR residuals before splitting.** They overlap and cannot serve as independent validation cohorts. Earlier global preparation and feature exploration also limit generalization claims. The ETR N236 80/20 test R² is 0.9277 (MAE 106.9 nm); training-only OOF R² is 0.6456. The same settings on all 343 prepared records give test R² 0.4840 (MAE 277.3 nm). These are conditional historical evaluations, not verified prospective accuracy.

The bead classification task excludes one missing label and one code 9, leaving N256; diameter ≥1,000 nm uses N258. SVC scores are decision margins, not probabilities. GB probability calibration has not been established. Generated recipes require experimental validation.

## Contents

| Folder | Contents |
|---|---|
| `03_Code` | Fixed benchmark, cohort audit, descriptor definitions and application model |
| `03_Code/optimization` | Recorded nested search implementation; default regression list restricted to the seven retained models |
| `04_Results` | All 42 fixed comparisons, predictions, 42 nested sensitivity comparisons, 12 classifier results, audits and model assets |
| `05_Application` | Local recipe interface and server |
| `06_Data` | Five archived prepared spreadsheets, including the full 343-record cohort |
| `02_Figures` | Separate vector PDF plots and high-resolution raster figures |

SVR and KRR are excluded from the retained regression comparison. Some historical optimizer implementation branches remain for source traceability; the default retained list contains seven models.

## Installation

Use Python 3.12 and a virtual environment. Exact package versions used to verify this package are in `requirements.txt` and `versions_tested.json`. Saved scikit-learn pipelines should be loaded with those versions.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python 03_Code/verify_revision.py
```

## Reproduce the analyses

```sh
python 03_Code/reproduce_study.py
python 03_Code/audit_full_cohort.py
python 03_Code/audit_curation.py
python 03_Code/make_figures.py
```

The benchmark writes metrics, OOF/test/train predictions and the seven deployment assets. It checks 42 comparisons against the archived reference with an absolute tolerance of 1e-7. Seeds, estimator settings and split construction are explicit in the source. The full-cohort audit keeps every prepared record; it does not reconstruct raw, unimputed measurements.

The curation audit reproduces N236 membership exactly. Reconstruction of the N252 residual screen differs by one boundary record; the archived N252 is preserved and its membership is mapped explicitly in the lineage CSV. Do not silently replace it with the reconstructed version. See `04_Results/historical_curation_audit.json`.

Rerun the nested search, if needed:

```sh
python 03_Code/optimization/optimize.py --task all --test-sizes 0.20,0.30,0.25 --trials 60 --outer-folds 5 --inner-folds 3 --device auto --jobs 8 --output 04_Results/optimization_rerun
```

Only XGBoost can use CUDA. The other retained estimators run on CPU. Nested regression uses shuffled KFold; fixed regression uses quantile-stratified folds. Their CV differences are not a paired estimate of tuning benefit. The original fixed setting is not guaranteed to occur in the randomized search. Preceding cohort and feature selection are not nested.

## Run the application

```sh
python 05_Application/server.py --port 8037
```

Open http://127.0.0.1:8037 in a browser. The deployed diameter models are fitted only on the 188 TRAIN observations of N236 80/20; the held-out 48 observations were not used for fitting these assets. The interface offers all seven regressors, GB/SVC classification, complete split-specific metrics and bounded candidate generation.

Eight numeric recipe inputs and polymer/solvent identities generate 24 descriptors. Total concentration is retained; separate polymer concentrations are not direct model inputs. See `03_Code/variable_dictionary.json` for abbreviations, units and original column names. Nominal solvent viscosity is not measured solution viscosity; PCHG/HBD are formulation proxies, not measured charge or independent physical mechanisms.

Nearest-training distance is descriptive and is not a prediction interval. Candidate target deviation measures agreement with the surrogate, not error measured on fabricated fibers.

## Data provenance

The files are archived prepared laboratory records of PCL, gelatin and blend electrospinning. The source order is retained. Per-record measurement counts, raw image measurements and uniform uncertainty estimates are not available in this archive. Existing SEM panels illustrate original laboratory morphologies; they are not experiments validating generated recipes.

The input workbooks retain historical columns for provenance. Only the explicit 24-column schema is supplied to the retained models. Original unknown bead labels must not be interpreted as bead absence.

## Archival DOI and citation

Use `CITATION.cff` for software attribution. A Zenodo DOI has not yet been assigned. Follow `PUBLISH_ZENODO.md` to archive a versioned release and add its actual DOI to the manuscript and metadata. No DOI is invented here.

The repository contains research code and data, not the authors' cover letter or unpublished manuscript files. No specific grant funding or competing interests were declared for this work. AI tools assisted code preparation and language editing; scientific interpretation and submission remain the authors' responsibility.
