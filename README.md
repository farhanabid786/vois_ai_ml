# AquaLens — Water Quality Prediction

VOIS AICTE project using the supplied `water_potability.csv`. The notebook is the main analysis deliverable; FastAPI and the responsive React + TypeScript dashboard provide an interactive companion.

> Educational screening estimate only. Model predictions are not laboratory results or water-safety certification.

## Data and model

The source has 3,276 rows and nine measurements, with 1,998 non-potable and 1,278 potable labels. The model samples 1,200 rows per class without replacement, then uses a 1,000-per-class training split and 200-per-class held-out test split for evaluation. The selected deployment model is refit on all 1,200 rows per class. Measurement gaps use mean or median values selected by training-fold validation; the exported model-ready dataset has no nulls. Model performance is reported as measured; 90% accuracy is not assumed.

The training workflow audits blanks, NaN/null tokens, zeroes, invalid values, duplicates and class counts; charts distributions and IQR outliers; then compares six compact classifiers, pH feature engineering and training-only IQR filters using five-fold cross-validation. It tunes all candidates and saves the cross-validation winner. The held-out score is reported from the pre-refit evaluation model; BIS limits are documented for context, but not used to discard valid observations of non-potable water.

## Run locally

From the repository root in PowerShell:

```powershell
py -3.10 -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python backend/train_model.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/water_quality_analysis.ipynb
```

Start the API from the root in a terminal:

```powershell
uvicorn backend.app.main:app --reload
```

Start the dashboard in another terminal:

```powershell
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run dev
```

The dashboard runs at `http://127.0.0.1:5173`; API docs are at `http://127.0.0.1:8000/docs`.

## Deploy

Push this repository to GitHub, deploy the FastAPI service from `render.yaml` on Render, then import the repository into Vercel with `frontend` as its root directory. The production frontend uses `https://aqua-water-quality-api.onrender.com` by default; set Vercel's `VITE_API_URL` only if Render assigns a different hostname. Full steps are in [`docs/render-deployment.md`](docs/render-deployment.md).

## Project files

- `notebooks/water_quality_analysis.ipynb` — audit, charts, CV model selection, held-out results and exports.
- `backend/train_model.py` — repeatable data cleaning and training entry point.
- `artifacts/` — saved model and measured metrics.
- `exports/balanced_training_data.csv` — 2,400 balanced rows, means applied with training-only values, no nulls.
- `exports/` — quality audit, CV/tuning comparisons, held-out predictions and charts.
- `docs/water-quality-ranges.md` — BIS context and limits of interpreting this dataset.
- `docs/wqi-methodology.md` — why this CSV cannot support a defensible water-quality index.
- `render.yaml` — Render FastAPI deployment configuration.
- `frontend/vercel.json` — Vercel build and single-page routing configuration.

## Submission checklist

Submit only the assigned project by **9 December 2026**. Keep the GitHub repository accessible, use the provided project template and recommended dataset, verify the AICTE Student ID and registered internship email, and avoid duplicate submissions. The form is [Project Submission Form](https://forms.gle/74zxJxX3qbmCC2Nf9). Complete the supplied slide template with any required personal and repository details before submitting. Keep the work original and report results honestly.
