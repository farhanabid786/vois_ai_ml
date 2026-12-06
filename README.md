# AquaLens — VOIS November Batch

Water potability prediction project for the VOIS AI/ML internship, November batch. Built by **Farhan Abid** (AICTE Student ID: `STU68c7e5021f68a1757930754`).

AquaLens analyzes the supplied `water_potability.csv`, trains a compact classification pipeline, and provides a FastAPI service with a responsive React + TypeScript dashboard. The model estimates the dataset label; it is not a water-safety test or laboratory result.

## Results

- Source data: 3,276 records, nine measurements; 1,998 non-potable and 1,278 potable labels.
- Balanced sample: 1,200 records per class. Evaluation used 1,000 per class for training and a separate 200 per class for testing.
- Selected model: weighted soft voting; measured holdout accuracy: **64.75%**. Potable recall was **49.5%**, so accuracy alone is not sufficient for a safety decision.
- Missing measurements are imputed within the training pipeline. The notebook includes data audits, visual analysis, outlier review, model comparison, tuning and evaluation.

## Fork and run

1. Open this repository on GitHub and select **Fork**. Clone your fork, replacing `<your-username>` with your GitHub account:

   ```bash
   git clone https://github.com/<your-username>/vois_ai_ml.git
   cd vois_ai_ml
   ```

2. Create and activate a Python 3.10 environment:

   ```powershell
   py -3.10 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   On macOS or Linux, use `python3.10 -m venv .venv` and `source .venv/bin/activate` instead. Install dependencies and start the API:

   ```bash
   python -m pip install -r backend/requirements.txt
   uvicorn backend.app.main:app --reload
   ```

   The local API is at `http://127.0.0.1:8000`; interactive API documentation is at `/docs`.

3. In another terminal with Node.js 20+ and pnpm available, install and start the dashboard:

   ```bash
   cd frontend
   pnpm install --frozen-lockfile
   pnpm run dev
   ```

   Open the Vite URL printed in the terminal. Local development connects to the API at `127.0.0.1:8000`. Production builds use the deployed API at `https://aqua-water-quality-api.onrender.com` by default.

4. To retrain and regenerate model outputs from the repository root, run `python backend/train_model.py`. To explore the analysis notebook, open `notebooks/water_quality_analysis.ipynb` in Jupyter.

## Project files

- `notebooks/` — analysis and visualizations.
- `backend/` — training pipeline, preprocessing and FastAPI app.
- `frontend/` — responsive React + TypeScript dashboard.
- `artifacts/` — saved model and evaluation metrics.
- `exports/` — balanced sample, evaluation outputs and figures.
- `docs/` — water-quality and WQI methodology notes.
- `water_potability.csv` — supplied source dataset.
- `deliverables/VOIS Nov Batch.pptx` — final presentation prepared with the supplied VOIS slide template.

## Live API

- API status: [aqua-water-quality-api.onrender.com](https://aqua-water-quality-api.onrender.com/)
- Interactive docs: [aqua-water-quality-api.onrender.com/docs](https://aqua-water-quality-api.onrender.com/docs)

Predictions are educational estimates only. Confirm any real drinking-water concern with an accredited laboratory.

## Submission

Submit this assigned project by **9 December 2026** using the [project submission form](https://forms.gle/74zxJxX3qbmCC2Nf9). Use the supplied dataset and final presentation, submit once, and check the AICTE ID above and your registered internship email before submitting. Keep the submitted work original and report measured results accurately.
