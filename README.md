# HMDA Mortgage Application Decisions (MLDA CW1)

Module: 6COSC017C-n Machine Learning and Data Analytics - CW1
Student ID: 21973

## Business question

Can a lender predict, at the time of application, whether a **home purchase mortgage application** will be
**approved or denied**? The model is designed as a **pre-screening tool** for an underwriting team: applications
with a high risk of denial are flagged early, so officers can request documents or advise the applicant, while the
final decision stays with a human. Target: `denied` (1 = application denied, 0 = loan originated).

## Data

Public US government data from the FFIEC HMDA Platform (https://ffiec.cfpb.gov/), not from Kaggle.
Licence: HMDA data is published by US federal agencies for public use; works of the US government are not
subject to copyright (17 U.S.C. § 105).

**1. HMDA applications (2023 and 2024)** from the HMDA Data Browser (https://ffiec.cfpb.gov/data-browser/),
downloaded on 27.10.2026 with these filters: nationwide, loan purpose = home purchase, action taken =
1 (originated) or 3 (denied).

* 2023: https://ffiec.cfpb.gov/data-browser/data/2023?category=nationwide&actions_taken=1,3&loan_purposes=1
* 2024: https://ffiec.cfpb.gov/data-browser/data/2024?category=nationwide&actions_taken=1,3&loan_purposes=1

Save them as `data/raw/hmda_2023_purchase_orig_denied.csv` (about 1.57 GB, 4,091,982 rows) and
`data/raw/hmda_2024_purchase_orig_denied.csv` (about 1.59 GB, 4,158,055 rows).

**2. HMDA Transmittal Sheet (lender type and size)**, one row per lender per year, joined on
`activity_year` + `lei`. Downloaded on 02.11.2026:

* 2023: https://files.ffiec.cfpb.gov/static-data/snapshot/2023/2023_public_ts_csv.zip
* 2024: https://files.ffiec.cfpb.gov/static-data/snapshot/2024/2024_public_ts_csv.zip

Unzip both and keep only the CSV inside: `data/raw/2023_public_ts_csv.csv` and `data/raw/2024_public_ts_csv.csv`
(the 2023 zip also has a `__MACOSX` folder, which can be ignored).

**Sample:** a 1.25% random sample of every 500,000-row chunk, with a fixed seed per chunk (42, 43, ...), gives
103,126 applications (about 15% denied, the same as the full data). Column definitions: HMDA documentation at
https://ffiec.cfpb.gov/documentation/.

The raw files are too large for git (about 3 GB). Put them in `data/raw/` and run the notebook from the top:
section A creates the sample files in `data/processed/`. The prepared data, the trained model and the result
tables are committed, so the app works without downloading the raw data.

## Repository structure

* `notebooks/01_hmda_ml_pipeline.ipynb` the full analysis: A load, B EDA, C preparation, D training, E evaluation, F conclusions
* `app/` Streamlit multi-page app (`Home.py` + `pages/`)
* `models/` final model (`final_model.joblib`) and result tables used by the app
* `data/raw/` raw downloads (not committed), `data/processed/` prepared data used by the app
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

Run all cells from the top. Section A needs the raw files (about 3 minutes); the full notebook takes about
8-10 minutes on a laptop.

## Run the app

```bash
uv run streamlit run app/Home.py
```

Deployed app: https://hmda-loan-decisions-21973.streamlit.app/

The app runs on the free Streamlit Community Cloud, which puts an app to sleep after a few days without
visitors. If the page says "This app has gone to sleep due to inactivity", click **Yes, get this app back up!**
and wait about a minute while it starts again. The app then works as usual.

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
