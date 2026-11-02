# HMDA Mortgage Application Decisions (MLDA CW1)

Module: 6COSC017C-n Machine Learning and Data Analytics - CW1
Student ID: <21973>

## Business question

<one or two sentences: who is the stakeholder, what decision, what target>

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
section A rebuilds the files in `data/processed/`. The processed sample files are committed, so sections B onwards
and the app also work without downloading the raw data.

## Repository structure

* `data/` raw and processed data (raw is not committed)
* `notebooks/` Jupyter notebook(s)
* `src/` reusable code (loading, preprocessing, evaluation)
* `app/` Streamlit multi-page app
* `models/` saved models
* `report/` report files
* `docs/` problem statement, decision log, session notes

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter lab notebooks/
```

## Run the app

```bash
streamlit run app/Home.py
```

Deployed app: <link>

## Reproducibility

<requirements.txt + lock file or Dockerfile - fill in later>

## Weekly milestones

|Week|Milestone|
|-|-|
|1|Repo, environment, data download|
|2|Section A: chunked loading, random sample, lender join|



