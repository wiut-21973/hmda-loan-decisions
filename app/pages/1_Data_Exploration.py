import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import dti_band_label, DTI_ORDER, load_data

st.set_page_config(page_title="Data Exploration", page_icon="🔎", layout="wide")
st.title("1. Data Exploration")

data = load_data().copy()
data["dti"] = data["dti_band"].apply(dti_band_label)
data["lender_agency"] = data["lender_agency"].fillna("Unknown (no lender match)")

# ---------------- filters
st.sidebar.header("Filters")
years = st.sidebar.multiselect("Year", sorted(data["activity_year"].unique()),
                               default=sorted(data["activity_year"].unique()))
loan_types = st.sidebar.multiselect("Loan type", sorted(data["loan_type"].dropna().unique()),
                                    default=sorted(data["loan_type"].dropna().unique()))
lenders = st.sidebar.multiselect("Lender type", sorted(data["lender_agency"].dropna().unique()),
                                 default=sorted(data["lender_agency"].dropna().unique()))

view = data[data["activity_year"].isin(years) & data["loan_type"].isin(loan_types)
            & data["lender_agency"].isin(lenders)]

if view.empty:
    st.warning("No applications match these filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Applications", f"{len(view):,}")
c2.metric("Denied", f"{view['denied'].mean() * 100:.1f}%")
c3.metric("Median loan amount", f"${view['loan_amount'].median():,.0f}")
c4.metric("Median income", f"${view['income'].median() * 1000:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Target", "Distributions", "Denial rate by category",
                                        "Correlation", "Missing values"])

# ---------------- target
with tab1:
    st.subheader("Approved vs denied")
    counts = view["denied"].map({0: "Approved", 1: "Denied"}).value_counts()
    st.bar_chart(counts)
    st.markdown("The classes are **imbalanced** (about 85% approved, 15% denied), so accuracy alone is "
                "misleading. The models use class weights, a stratified split and precision/recall/F1/ROC-AUC.")

# ---------------- distributions
with tab2:
    numeric_options = {
        "Loan amount ($)": "loan_amount",
        "Income ($ thousands)": "income",
        "Property value ($)": "property_value",
        "Loan-to-value ratio (%)": "loan_to_value_ratio",
        "Loan-to-income ratio": "loan_to_income",
        "Loan term (months)": "loan_term",
        "Tract income % of area median": "tract_to_msa_income_percentage",
        "Tract minority population %": "tract_minority_population_percent",
    }
    left, right = st.columns([1, 3])
    label = left.selectbox("Feature", list(numeric_options))
    col = numeric_options[label]
    use_log = left.checkbox("Log scale", value=col in ["loan_amount", "income", "property_value", "loan_to_income"])
    by_class = left.checkbox("Split by outcome", value=True)

    values = view[[col, "denied"]].dropna()
    values = values[values[col] > 0] if use_log else values
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=values, x=col, hue="denied" if by_class else None, bins=50, log_scale=use_log,
                 stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title(f"Histogram of {label}")
    sns.boxplot(data=values, x="denied", y=col, showfliers=False, ax=axes[1])
    if use_log:
        axes[1].set_yscale("log")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Approved", "Denied"])
    axes[1].set_title("Box plot by outcome (outliers hidden)")
    right.pyplot(fig)

    stats_table = values.groupby("denied")[col].describe().rename(index={0: "Approved", 1: "Denied"})
    stats_table["skewness"] = values.groupby("denied")[col].skew().values
    st.dataframe(stats_table.round(2))

# ---------------- categories
with tab3:
    cat_options = {
        "Debt-to-income band": "dti",
        "Construction method": "construction_method",
        "Loan type": "loan_type",
        "Lender type": "lender_agency",
        "Automated underwriting system": "aus-1",
        "Credit score model": "credit_score_model",
        "Lien status": "lien_status",
        "Occupancy type": "occupancy_type",
        "Race (fairness view only)": "derived_race",
        "Sex (fairness view only)": "derived_sex",
    }
    label = st.selectbox("Category", list(cat_options))
    col = cat_options[label]
    table = view.groupby(view[col].fillna("Missing"))["denied"].agg(["mean", "size"])
    table.columns = ["denied %", "applications"]
    table["denied %"] = (table["denied %"] * 100).round(1)
    if col == "dti":
        table = table.reindex(DTI_ORDER + ["Missing"]).dropna()
    else:
        table = table.sort_values("denied %", ascending=False)
    st.bar_chart(table["denied %"], horizontal=True)
    st.caption(f"Overall denial rate in the current view: {view['denied'].mean() * 100:.1f}%")
    st.dataframe(table)

# ---------------- correlation
with tab4:
    corr_cols = ["log_loan_amount", "log_income", "log_loan_to_income", "loan_to_value_ratio", "loan_term",
                 "dti_band", "tract_population", "tract_minority_population_percent",
                 "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
                 "tract_owner_occupied_units", "tract_median_age_of_housing_units", "log_lender_size", "denied"]
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(view[corr_cols].corr(method=method), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"{method.title()} correlation matrix (prepared features)")
    st.pyplot(fig)
    st.markdown("Spearman uses ranks and is robust to the extreme values of the money columns; on the raw "
                "(unlogged) values, Pearson hides the real relationships (see notebook section B.7).")

# ---------------- missing values
with tab5:
    missing = (view.isnull().mean() * 100).round(2)
    missing = missing[missing > 0].sort_values(ascending=False)
    st.markdown("Share of missing values after converting the HMDA codes (\"Exempt\", 1111, 8888) and impossible "
                "values to NaN (notebook C.2-C.3). These are filled inside the model pipeline.")
    st.bar_chart(missing, horizontal=True)
    rate = pd.DataFrame({
        "approved missing %": view[view["denied"] == 0][missing.index].isnull().mean() * 100,
        "denied missing %": view[view["denied"] == 1][missing.index].isnull().mean() * 100,
    }).round(1)
    st.dataframe(rate)
