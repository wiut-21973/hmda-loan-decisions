import streamlit as st

from utils import load_bundle, load_counts, load_data, load_results

st.set_page_config(page_title="HMDA Mortgage Decisions", page_icon="🏠", layout="wide")

st.title("Predicting mortgage application outcomes (HMDA 2023-2024)")

st.markdown("""
**Business question.** Can a lender predict, at the time of application, whether a **home purchase mortgage
application** will be **approved or denied**? Such a model could support an underwriting team as a
**pre-screening tool**: applications with a high risk of denial can be flagged early, so officers can ask for
documents or advise the applicant, while the final decision stays with a human.

**Data.** Public US government data from the FFIEC HMDA Platform (Home Mortgage Disclosure Act):
nationwide home purchase applications from 2023 and 2024 that were either originated (approved) or denied,
joined with the HMDA Transmittal Sheet (lender type and size). A 1.25% random sample is used.
""")

data = load_data()
counts = load_counts()
bundle = load_bundle()
_, _, test, _ = load_results()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Applications in full data", f"{counts['total_rows'].sum():,}")
c2.metric("Applications in sample", f"{len(data):,}")
c3.metric("Denied in sample", f"{data['denied'].mean() * 100:.1f}%")
c4.metric(f"Final model: {bundle['model_name']}", f"ROC-AUC {test.loc[bundle['model_name'], 'ROC-AUC']:.3f}")

st.markdown("""
### Pages
| Page | What it shows |
|---|---|
| **1 Data Exploration** | Filters, class balance, distributions, denial rates by category, correlation matrix, missing values |
| **2 Preprocessing** | Every data preparation step and why; interactive comparison of transformations, scalers and outlier capping |
| **3 Model Training** | Train one of the four algorithms with your own hyperparameters and see the validation results |
| **4 Model Evaluation** | Dashboard: comparison of all tuned models on the test set, ROC and PR curves, threshold slider, fairness check |
| **5 Predict an Application** | Enter a new application and get the final model's prediction |

Use the sidebar on the left to move between pages.
""")

st.caption("Coursework project for 6COSC017C-n Machine Learning and Data Analytics. "
           "For demonstration only: not a real lending decision tool.")
