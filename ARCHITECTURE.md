# Water Quality Prediction and Analysis

## Architecture

```mermaid
flowchart LR
    CSV[Provided water_potability.csv] --> CLEAN[Audit, clean, balance and impute]
    CLEAN --> NB[Notebook: charts, outliers, CV and evaluation]
    NB --> MODEL[Compact saved scikit-learn pipeline]
    MODEL --> API[FastAPI prediction and summary endpoints]
    API --> UI[Responsive React + TypeScript dashboard]
```

## Data decisions

- The assigned CSV has 3,276 rows, nine numeric predictors and a binary `Potability` label.
- There are missing values in pH, sulphate and trihalomethanes. The valid source labels contain 1,998 class 0 (non-potable) and 1,278 class 1 (potable) rows, so the balanced sample selects 1,200 from each without replacement.
- Evaluate within each class using 1,000 training and 200 held-out test rows. Mean and median imputation are compared inside CV folds. After holdout evaluation, refit the selected deployment model on all 1,200 rows per class; the exported balanced training file has no nulls.
- Invalid numeric readings, impossible pH values, negative measurements, invalid labels and duplicate full rows are removed or excluded. Zero in the target means non-potable and is valid; zero-valued measurements are audited, not indiscriminately discarded.
- BIS/CGWB drinking-water limits inform interpretation, not row deletion. The CSV has no unit metadata, no chloride field, and does not establish that `Solids` is TDS. A standards limit can identify a concerning sample, but values above it may be valid examples of non-potable water.

## Training and app

- The concise notebook audits missing values, target ratio, zeroes, duplicates and invalid measurements; renders missingness, distribution, correlation, box/outlier, confusion, ROC, precision-recall and calibration charts; screens six compact classifiers with mean/median imputation, raw/engineered features and retain/1.5-IQR/3-IQR strategies in five-fold CV, then fine-tunes all candidates. A weighted soft-voting ensemble is kept only when its CV score is higher.
- IQR deletion is considered only on training folds and selected only when it improves CV accuracy by at least one percentage point. Any held-out sample stays untouched. A compact model is tuned with regularization and a fixed seed; no 90%+ result is promised without evidence.
- pH deviation and a pH standards-range indicator are additional exploratory features. The service requires all nine input fields; the saved pipeline applies training-set means if any field is null.
- FastAPI exposes `/health`, `/api/summary` and `/api/predict`. The prediction endpoint validates all nine measurements and clearly labels its output as educational screening.
- The responsive sky-blue React dashboard shows cleaned-data counts, held-out performance, feature importance and sample prediction. It identifies Farhan Abid and AICTE ID `STU68c7e5021f68a1757930754` as provided by the learner.
- Root `render.yaml` configures a free API and static frontend. The compressed model is a build artifact; runtime file persistence is not required. Render free web services can sleep when idle.

## Submission requirements

- Submit only the assigned project by **9 December 2026** through the supplied form.
- Keep the GitHub repository accessible for evaluation; use the provided template and assigned dataset.
- Verify the AICTE Student ID and registered internship email; make one reviewed submission.
- Preserve original work and state data limitations and measured results clearly.

The remaining external step is for the learner to push the finished work to their accessible GitHub repository and submit the form. No repository access or registered email was provided in this workspace.
