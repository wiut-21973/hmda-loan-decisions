"""Shared helpers for the Streamlit app: file paths, cached loaders and the
preparation of a single new application (the same steps as notebook section C)."""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "model_data.parquet"
COUNTS_FILE = ROOT / "data" / "processed" / "full_data_counts.csv"
MODEL_FILE = ROOT / "models" / "final_model.joblib"
RESULTS_DIR = ROOT / "models"

DTI_ORDER = ["<20%", "20%-<30%", "30%-<36%", "36%-<50%", "50%-60%", ">60%"]


@st.cache_data
def load_data():
    return pd.read_parquet(DATA_FILE)


@st.cache_data
def load_counts():
    return pd.read_csv(COUNTS_FILE)


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_results():
    tuning = pd.read_csv(RESULTS_DIR / "tuning_results.csv", index_col=0)
    validation = pd.read_csv(RESULTS_DIR / "validation_results.csv", index_col=0)
    test = pd.read_csv(RESULTS_DIR / "test_results.csv", index_col=0)
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv", index_col=0)
    return tuning, validation, test, predictions


def dti_band_label(band):
    """1-6 -> readable debt-to-income band."""
    if pd.isna(band):
        return "Missing"
    return DTI_ORDER[int(band) - 1]


def build_preprocessor(numeric_features, binary_features, categorical_features):
    """The same ColumnTransformer as notebook section C.8."""
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric_features),
        ("bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), binary_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
    ])


def prepare_application(inputs, bundle):
    """Turn the values typed into the form into one row with the model's features
    (feature engineering from notebook C.4 and the outlier caps from C.7)."""
    loan = inputs["loan_amount"]
    income = inputs["income"]                     # in thousands of dollars
    row = {
        "log_loan_amount": np.log(loan),
        "log_income": np.log(income),
        "log_loan_to_income": np.log(loan / (income * 1000)),
        "loan_to_value_ratio": inputs["loan_to_value_ratio"],
        "loan_term": inputs["loan_term"],
        "dti_band": DTI_ORDER.index(inputs["dti"]) + 1,
        "tract_population": inputs["tract_population"],
        "tract_minority_population_percent": inputs["tract_minority_population_percent"],
        "ffiec_msa_md_median_family_income": inputs["ffiec_msa_md_median_family_income"],
        "tract_to_msa_income_percentage": inputs["tract_to_msa_income_percentage"],
        "tract_owner_occupied_units": inputs["tract_owner_occupied_units"],
        "tract_median_age_of_housing_units": inputs["tract_median_age_of_housing_units"],
        "log_lender_size": np.log(inputs["lender_lar_count"]),
        "dti_missing": 0,
        "ltv_missing": 0,
        "has_co_applicant": 1 if inputs["has_co_applicant"] else 0,
    }
    for col in bundle["categorical_features"]:
        row[col] = inputs[col]

    x = pd.DataFrame([row])[bundle["features"]]
    for col, (low, high) in bundle["caps"].items():
        x[col] = x[col].clip(low, high)
    return x
