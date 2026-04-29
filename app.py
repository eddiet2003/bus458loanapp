import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Loan Approval Predictor", page_icon="💰", layout="centered")

st.title("💰 Loan Approval Predictor")
st.markdown("**BUS 458 Final — Loan Data Analysis**")
st.markdown("Enter applicant details below to predict approval likelihood and identify the optimal lender to maximize platform revenue.")
st.divider()

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Exact column order from training
FEATURE_COLS = [
    'Requested_Loan_Amount', 'FICO_score', 'Monthly_Gross_Income',
    'Monthly_Housing_Payment', 'Ever_Bankrupt_or_Foreclose',
    'Reason_credit_card_refinancing', 'Reason_debt_conslidation',
    'Reason_home_improvement', 'Reason_major_purchase', 'Reason_other',
    'Fico_Score_group_fair', 'Fico_Score_group_good', 'Fico_Score_group_poor',
    'Fico_Score_group_very_good', 'Employment_Status_part_time',
    'Employment_Status_unemployed', 'Employment_Sector_communication_services',
    'Employment_Sector_consumer_discretionary', 'Employment_Sector_consumer_staples',
    'Employment_Sector_energy', 'Employment_Sector_financials',
    'Employment_Sector_health_care', 'Employment_Sector_industrials',
    'Employment_Sector_information_technology', 'Employment_Sector_materials',
    'Employment_Sector_real_estate', 'Employment_Sector_utilities',
    'Lender_B', 'Lender_C'
]

BOUNTIES = {"A": 250, "B": 350, "C": 150}

st.subheader("Applicant Information")
col1, col2 = st.columns(2)

with col1:
    fico_score = st.slider("FICO Score", 300, 850, 650)
    fico_group = st.selectbox("FICO Score Group", ["excellent", "very_good", "good", "fair", "poor"])
    monthly_income = st.number_input("Monthly Gross Income ($)", min_value=500, max_value=50000, value=5000, step=100)
    housing_payment = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=10000, value=1000, step=50)

with col2:
    loan_amount = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=150000, value=20000, step=500)
    employment_status = st.selectbox("Employment Status", ["full_time", "part_time", "unemployed"])
    employment_sector = st.selectbox("Employment Sector", [
        "information_technology", "health_care", "real_estate", "financials",
        "consumer_staples", "consumer_discretionary", "industrials", "materials",
        "utilities", "energy", "communication_services", "Unknown"
    ])
    reason = st.selectbox("Loan Purpose", [
        "cover_an_unexpected_cost", "credit_card_refinancing",
        "debt_conslidation", "home_improvement", "major_purchase", "other"
    ])

ever_bankrupt = st.selectbox("Ever Declared Bankruptcy or Foreclosure?", [0, 1],
                              format_func=lambda x: "Yes" if x == 1 else "No")

st.divider()

def build_input(lender):
    row = {col: 0 for col in FEATURE_COLS}

    # Numeric features
    row['Requested_Loan_Amount'] = loan_amount
    row['FICO_score'] = fico_score
    row['Monthly_Gross_Income'] = monthly_income
    row['Monthly_Housing_Payment'] = housing_payment
    row['Ever_Bankrupt_or_Foreclose'] = ever_bankrupt

    # Reason (drop_first dropped 'cover_an_unexpected_cost')
    if reason != "cover_an_unexpected_cost":
        col_name = f"Reason_{reason}"
        if col_name in row:
            row[col_name] = 1

    # FICO group (drop_first dropped 'excellent')
    if fico_group != "excellent":
        col_name = f"Fico_Score_group_{fico_group}"
        if col_name in row:
            row[col_name] = 1

    # Employment status (drop_first dropped 'full_time')
    if employment_status != "full_time":
        col_name = f"Employment_Status_{employment_status}"
        if col_name in row:
            row[col_name] = 1

    # Employment sector
    col_name = f"Employment_Sector_{employment_sector}"
    if col_name in row:
        row[col_name] = 1

    # Lender (drop_first dropped 'A')
    if lender == "B":
        row['Lender_B'] = 1
    elif lender == "C":
        row['Lender_C'] = 1

    return pd.DataFrame([row])[FEATURE_COLS]

if st.button("🔍 Predict Approval & Optimal Lender", use_container_width=True):
    results = {}
    for lender in ["A", "B", "C"]:
        X_input = build_input(lender)
        prob = model.predict_proba(X_input)[0][1]
        results[lender] = {"prob": prob, "expected_revenue": prob * BOUNTIES[lender]}

    best_lender = max(results, key=lambda l: results[l]["expected_revenue"])

    st.subheader("Prediction Results")
    res_col1, res_col2, res_col3 = st.columns(3)
    for col, lender in zip([res_col1, res_col2, res_col3], ["A", "B", "C"]):
        prob = results[lender]["prob"]
        rev  = results[lender]["expected_revenue"]
        with col:
            st.metric(
                label=f"Lender {lender} {'⭐ BEST' if lender == best_lender else ''}",
                value=f"{prob*100:.1f}% approval",
                delta=f"${rev:.2f} expected revenue"
            )

    st.divider()
    overall_prob = results[best_lender]["prob"]
    if overall_prob >= 0.5:
        st.success(f"✅ **Likely Approved** — Route to **Lender {best_lender}** for maximum expected revenue of **${results[best_lender]['expected_revenue']:.2f}**")
    elif overall_prob >= 0.2:
        st.warning(f"⚠️ **Borderline** — Best option is **Lender {best_lender}** with {overall_prob*100:.1f}% approval probability and **${results[best_lender]['expected_revenue']:.2f}** expected revenue")
    else:
        st.error(f"❌ **Likely Denied** — Low approval probability. Best option if submitted: **Lender {best_lender}**")

    st.subheader("Expected Revenue Breakdown")
    rev_data = pd.DataFrame({
        "Lender": list(results.keys()),
        "Approval Probability (%)": [round(v["prob"]*100, 1) for v in results.values()],
        "Bounty ($)": [BOUNTIES[l] for l in results.keys()],
        "Expected Revenue ($)": [round(v["expected_revenue"], 2) for v in results.values()]
    })
    st.dataframe(rev_data.set_index("Lender"), use_container_width=True)

st.divider()
st.caption("BUS 458 Final Project · Logistic Regression Model · Trained on 69,831 loan applications")
