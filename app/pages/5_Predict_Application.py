import streamlit as st

from utils import DTI_ORDER, load_bundle, load_data, load_results, prepare_application

st.set_page_config(page_title="Predict an Application", page_icon="🧾", layout="wide")
st.title("5. Predict a new application")
st.markdown("Enter the details of a home purchase mortgage application. The final model returns a **denial risk "
            "score** between 0 and 1 and flags the application if the score is above the decision threshold. "
            "*For demonstration only: not a lending decision.*")

bundle = load_bundle()
data = load_data()


def options(col):
    """Categories ordered from most to least common, so the default is the typical value."""
    return list(data[col].value_counts().index)


with st.form("application"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Loan and applicant")
        loan_amount = st.number_input("Loan amount ($)", 5_000, 5_000_000, 235_000, step=5_000)
        ltv = st.number_input("Loan-to-value ratio (%)", 1.0, 150.0, 80.0, step=0.5,
                              help="Loan amount / property value. 80% = the usual 20% down payment.")
        income = st.number_input("Yearly income ($)", 1_000, 5_000_000, 153_000, step=1_000)
        dti = st.selectbox("Debt-to-income ratio", DTI_ORDER, index=3)
        loan_term = st.selectbox("Loan term (months)", [360, 300, 240, 180, 120], index=0)
        has_co = st.checkbox("Co-applicant", value=False)
    with c2:
        st.subheader("Loan characteristics")
        loan_type = st.selectbox("Loan type", options("loan_type"))
        lien = st.selectbox("Lien status", options("lien_status"))
        construction = st.selectbox("Construction method", options("construction_method"))
        score_model = st.selectbox("Credit score model", options("credit_score_model"))
        aus = st.selectbox("Automated underwriting system", options("aus-1"))
        lender = st.selectbox("Lender type", options("lender_agency"))
    with c3:
        st.subheader("Other")
        submission = st.selectbox("Submission of application", options("submission_of_application"))
        open_end = st.selectbox("Open-end line of credit", options("open-end_line_of_credit"), index=0)
        interest_only = st.selectbox("Interest-only payments", options("interest_only_payment"), index=0)
        balloon = st.selectbox("Balloon payment", options("balloon_payment"), index=0)
        business = st.selectbox("Business or commercial purpose", options("business_or_commercial_purpose"), index=0)
        with st.expander("Neighbourhood and lender size"):
            tract_income_pct = st.number_input("Tract income % of area median", 0.0, 500.0, 132.0)
            area_income = st.number_input("Area median family income ($)", 10_000, 300_000, 94_100)
            minority = st.number_input("Tract minority population %", 0.0, 100.0, 9.6)
            population = st.number_input("Tract population", 0, 40_000, 5_851)
            owner_units = st.number_input("Tract owner-occupied units", 0, 10_000, 2_024)
            housing_age = st.number_input("Median age of housing (years)", 0, 100, 38)
            lender_size = st.number_input("Lender size (applications per year)", 1, 600_000, 23_700)
    submitted = st.form_submit_button("Predict", type="primary")
st.caption("The default values are a real, typical approved application from the sample (conventional loan, "
           "site-built home, 80% loan-to-value, DTI 36-49%).")

if submitted:
    inputs = {
        "loan_amount": loan_amount, "income": income / 1000,
        "loan_to_value_ratio": ltv, "loan_term": loan_term, "dti": dti,
        "has_co_applicant": has_co, "tract_population": population, "tract_minority_population_percent": minority,
        "ffiec_msa_md_median_family_income": area_income, "tract_to_msa_income_percentage": tract_income_pct,
        "tract_owner_occupied_units": owner_units, "tract_median_age_of_housing_units": housing_age,
        "lender_lar_count": lender_size,
        "loan_type": loan_type, "lien_status": lien, "construction_method": construction,
        "credit_score_model": score_model, "aus-1": aus, "lender_agency": lender,
        "submission_of_application": submission, "open-end_line_of_credit": open_end,
        "interest_only_payment": interest_only, "balloon_payment": balloon,
        "business_or_commercial_purpose": business,
    }
    x = prepare_application(inputs, bundle)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    threshold = bundle["threshold"]

    # compare the score with the scores of real test-set applications
    predictions = load_results()[3]
    score_col = predictions[bundle["model_name"]]
    lower_approved = (score_col[predictions["denied"] == 0] < prob).mean() * 100
    lower_denied = (score_col[predictions["denied"] == 1] < prob).mean() * 100

    c1, c2 = st.columns([1, 2])
    c1.metric("Denial risk score", f"{prob:.3f}")
    c1.metric("Loan-to-value", f"{inputs['loan_to_value_ratio']:.1f}%")
    c1.metric("Loan-to-income", f"{loan_amount / income:.2f}")
    c2.progress(min(prob, 1.0))
    if prob >= threshold:
        c2.error(f"**Flag for review**: the score is above the model's threshold ({threshold:.2f}). "
                 "Applications like this one were often denied.")
    else:
        c2.success(f"**Low risk**: the score is below the model's threshold ({threshold:.2f}).")
    c2.markdown(f"In the test set, **{lower_approved:.0f}%** of approved applications and **{lower_denied:.0f}%** "
                f"of denied applications had a lower score than this one.")
    c2.caption(f"Model: {bundle['model_name']}. The score is not a calibrated probability: the model was trained "
               "with extra weight on denied applications (scale_pos_weight), which pushes all scores up. "
               "The threshold was chosen on the validation set to maximise F1.")
    with st.expander("Prepared model input"):
        st.dataframe(x.T.rename(columns={0: "value"}).astype(str))
