import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import load_bundle, load_data

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("2. Preprocessing choices")

data = load_data()
bundle = load_bundle()

st.markdown("""
| Step | What was done | Why |
|---|---|---|
| Duplicates | 7 fully duplicated rows removed | The same application should not be counted twice |
| Special codes | "Exempt", 1111, 8888 → missing (NaN) | Otherwise a model treats them as real values |
| Error data | income ≤ 0, LTV > 150%, census values = 0, negative ages → NaN | Impossible values; the rest of the row is kept |
| Leakage | interest rate, rate spread, loan costs, purchaser type, HOEPA, preapproval, initially payable, denial reasons removed | Only known **after** the decision; would give a fake ~100% accuracy |
| Protected attributes | race, ethnicity, sex, age not used as inputs | Fair-lending law; used only for the fairness check |
| Feature engineering | DTI band (ordinal 1-6), missing flags for DTI/LTV, co-applicant flag, loan-to-income, log transforms, grouped credit score model | Findings of the EDA (strong signal, skewness, informative missingness) |
| Split | 70% train / 15% validation / 15% test, stratified, `random_state=42` | Honest evaluation; same 15% denied in every set |
| Outliers | capped at the 1st/99th percentile of the training set | Real but extreme values; limit their influence on KNN and logistic regression |
| Missing values | median (numeric), most frequent (binary), "Missing" category (categorical) | Median is robust to skew; missingness is informative |
| Scaling / encoding | StandardScaler (numeric), one-hot (categorical) | Distances and gradients need comparable scales; categories have no order |

All steps that **learn** from the data (caps, medians, means/standard deviations, categories) are fitted on the
training set only, inside a scikit-learn Pipeline.
""")

st.divider()
st.subheader("Try it: transformation and scaling of one feature")

options = {
    "Loan amount": ("loan_amount", "log_loan_amount"),
    "Income": ("income", "log_income"),
    "Loan-to-income ratio": ("loan_to_income", "log_loan_to_income"),
}
left, right = st.columns([1, 3])
label = left.selectbox("Feature", list(options))
raw_col, log_col = options[label]
scaler_name = left.radio("Scaler", ["StandardScaler", "MinMaxScaler"])
low_p, high_p = left.slider("Capping percentiles", 0.0, 10.0, (1.0, 1.0), step=0.5,
                            help="Values below the lower and above the upper percentile are set to the limit.")

values = data[[raw_col, log_col]].dropna()
values = values[np.isfinite(values[log_col])]
low = values[log_col].quantile(low_p / 100)
high = values[log_col].quantile(1 - high_p / 100)
capped = values[log_col].clip(low, high)
scaler = StandardScaler() if scaler_name == "StandardScaler" else MinMaxScaler()
scaled = scaler.fit_transform(capped.to_frame()).ravel()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(values[raw_col].clip(upper=values[raw_col].quantile(0.995)), bins=60)
axes[0].set_title(f"Raw (skewness {values[raw_col].skew():.1f})")
axes[1].hist(capped, bins=60, color="tab:orange")
axes[1].set_title(f"Log + capped (skewness {capped.skew():.2f})")
axes[2].hist(scaled, bins=60, color="tab:green")
axes[2].set_title(f"{scaler_name} (mean {scaled.mean():.2f}, std {scaled.std():.2f})")
right.pyplot(fig)
right.caption(f"Capping changed {(capped != values[log_col]).sum():,} of {len(values):,} values. "
              "The raw histogram is cut at the 99.5th percentile so that it is readable.")

st.divider()
st.subheader("Final model inputs")
c1, c2, c3 = st.columns(3)
c1.markdown("**Numeric (scaled)**\n\n" + "\n".join(f"- {f}" for f in bundle["numeric_features"]))
c2.markdown("**Binary flags**\n\n" + "\n".join(f"- {f}" for f in bundle["binary_features"]))
c3.markdown("**Categorical (one-hot)**\n\n" + "\n".join(f"- {f}" for f in bundle["categorical_features"]))

st.subheader("Outlier caps learned from the training set")
caps = pd.DataFrame(bundle["caps"], index=["1st percentile", "99th percentile"]).T
st.dataframe(caps.round(2))
