# HMDA Mortgage Application Decisions (MLDA CW1)

Module: 6COSC017C-n Machine Learning and Data Analytics - CW1
Student ID: 21973

## Business question

Can a lender predict, at the time of application, whether a **home purchase mortgage application** will be
**approved or denied**? The model is designed as a **pre-screening tool** for an underwriting team: applications
with a high risk of denial are flagged early, so officers can request documents or advise the applicant, while the
final decision stays with a human. Target: `denied` (1 = application denied, 0 = loan originated).

## Data

* Sources (both from the FFIEC HMDA Platform, https://ffiec.cfpb.gov/):
  1. HMDA applications (Data Browser), nationwide, home purchase loans, originated or denied
  2. HMDA Transmittal Sheet (lender type and size), joined on `activity_year` + `lei`
* Years: 2023 and 2024
* Licence / terms: <fill in from the FFIEC/CFPB data publication page>
* Sample: 1.25% simple random sample of every 500,000-row chunk, with a fixed seed per chunk (42, 43, ...),
  giving 103,126 applications (about 15% denied, the same as the full data)

The raw files are too large for git (about 3 GB). Download links, filters and exact file names are in
[`docs/data_sources.md`](docs/data_sources.md). Put the files in `data/raw/`, then run the notebook from the top:
section A rebuilds the files in `data/processed/`. The processed files and the trained model are committed, so
sections B onwards and the app also work without downloading the raw data.

## Repository structure

* `notebooks/01_hmda_ml_pipeline.ipynb` the full analysis: A load, B EDA, C preparation, D training, E evaluation, F conclusions
* `app/` Streamlit multi-page app (`Home.py` + `pages/`)
* `models/` final model (`final_model.joblib`) and result tables used by the app
* `data/raw/` raw downloads (not committed), `data/processed/` sample and prepared data
* `docs/` data sources, schema, problem statement, notes
* `report/` report files
* `Dockerfile` container for the app

## Setup

Option 1, with [uv](https://docs.astral.sh/uv/) (uses the exact versions in `uv.lock`):

```bash
uv sync
```

Option 2, with pip (versions pinned in `requirements.txt`, exported from `uv.lock`):

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.14 is used (see `pyproject.toml`).

## Run the notebook

```bash
uv run jupyter lab notebooks/
```

Run all cells from the top. Section A needs the raw files (about 3 minutes); section D tunes four models with
grid search (several minutes on a laptop).

## Run the app

```bash
uv run streamlit run app/Home.py
```

Deployed app: <link>

## Run the app with Docker

```bash
docker build -t hmda-app .
docker run -p 8501:8501 hmda-app
```

Then open http://localhost:8501.

## Reproducibility

* `uv.lock` locks every package version (native locking); `requirements.txt` is exported from it.
* `Dockerfile` builds the app in a container with the same versions (full containerisation).
* Fixed random seeds everywhere: sampling (42, 43, ... per chunk), train/validation/test split, models (`random_state=42`).
* All preprocessing that learns from data is fitted on the training set only, inside a scikit-learn Pipeline.

## Weekly milestones

|Week|Milestone|
|-|-|
|1|Repo, environment, data download|
|2|Section A: chunked loading, random sample, lender join|
|2|Section B: exploratory data analysis|
|2|Sections C-E: data preparation, model training and tuning, evaluation; Streamlit app; Dockerfile|
