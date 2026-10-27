# HMDA Mortgage Application Decisions (MLDA CW1)

Module: 6COSC017C-n Machine Learning and Data Analytics - CW1
Student ID: <21973>

## Business question

<one or two sentences: who is the stakeholder, what decision, what target>

## Data

* Source: FFIEC HMDA Platform (Modified LAR / Data Browser) - https://ffiec.cfpb.gov/
* Years: 2023-2024 (<update when final>)
* Licence / terms: <fill in from the FFIEC/CFPB data publication page>
* How the sample was built: <filters, sample size, random seed>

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
|1|Repo, problem statement, data loading|



