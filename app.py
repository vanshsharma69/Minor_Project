import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

st.set_page_config(
    page_title="Credit Wise",
    page_icon="💳",
    layout="wide",
)

# All preprocessing mirrors credit_wise.ipynb so column order matches training


@st.cache_resource
def load_artifacts():
    model = joblib.load("loan_model.pkl")
    scaler = joblib.load("scaler.pkl")
    raw_df = pd.read_csv("loan_approval_data.csv")
    return model, scaler, raw_df


def build_preprocessors(df: pd.DataFrame):
    df = df.copy()

    # Drop ID used only for tracking
    df = df.drop(columns=["Applicant_ID"], errors="ignore")

    # Basic imputation to align with notebook defaults
    categorical_cols = df.select_dtypes(include=["object"]).columns
    numerical_cols = df.select_dtypes(include=["number"]).columns
    if len(categorical_cols) > 0:
        df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])
    if len(numerical_cols) > 0:
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())

    # Label encode education
    le = LabelEncoder()
    df["Education_Level"] = le.fit_transform(df["Education_Level"])

    # One-hot encode remaining categoricals used during training
    ohe_cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Gender",
        "Employer_Category",
    ]
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    encoded = ohe.fit_transform(df[ohe_cols])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)

    df = pd.concat([df.drop(columns=ohe_cols), encoded_df], axis=1)

    # Feature engineering to mirror notebook
    df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    df["Credit_Score_sq"] = df["Credit_Score"] ** 2

    feature_cols = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"], errors="ignore").columns
    return le, ohe, feature_cols


def preprocess_input(user_input: dict, le: LabelEncoder, ohe: OneHotEncoder, feature_cols):
    row = pd.DataFrame([user_input])
    row = row.drop(columns=["Applicant_ID"], errors="ignore")

    row["Education_Level"] = le.transform(row["Education_Level"])

    ohe_cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Gender",
        "Employer_Category",
    ]
    encoded = ohe.transform(row[ohe_cols])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols))
    row = pd.concat([row.drop(columns=ohe_cols), encoded_df], axis=1)

    row["DTI_Ratio_sq"] = row["DTI_Ratio"] ** 2
    row["Credit_Score_sq"] = row["Credit_Score"] ** 2

    row = row.drop(columns=["Credit_Score", "DTI_Ratio"], errors="ignore")
    row = row.reindex(columns=feature_cols, fill_value=0)
    return row


def main():
    st.markdown(
        """
        <style>
        .hero {padding: 1.2rem 1.5rem; border-radius: 12px; background: linear-gradient(135deg, #0b7cc2, #0f9b8e); color: #fff;}
        .card {padding: 1rem; border: 1px solid #e5e7eb; border-radius: 10px; background: #fff; box-shadow: 0 10px 35px rgba(0,0,0,0.04); color: #0f172a;}
        .card ul li {color: #0f172a; line-height: 1.5;}
        .muted {color: #4b5563; font-size: 0.9rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h2 style="margin-bottom: 0.25rem;">Credit Wise Loan Approval</h2>
            <p style="margin: 0;">Submit borrower details and preview approval probability instantly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model, scaler, raw_df = load_artifacts()
    except FileNotFoundError:
        st.error("Missing model or scaler file. Please ensure loan_model.pkl and scaler.pkl exist.")
        return

    le, ohe, feature_cols = build_preprocessors(raw_df)

    def sorted_unique(col):
        return sorted(raw_df[col].dropna().unique().tolist())

    stats_cols = [
        "Applicant_Income",
        "Coapplicant_Income",
        "Loan_Amount",
        "Savings",
        "Credit_Score",
        "DTI_Ratio",
    ]
    stats = raw_df[stats_cols].describe(percentiles=[0.25, 0.5, 0.75]).T

    def default_value(col, fallback):
        if col in stats.index:
            return float(stats.loc[col, "50%"])
        return fallback

    st.sidebar.header("Tips")
    st.sidebar.write("Use typical borrower values; extremes may lower approval odds.")
    st.sidebar.write("Debt-to-income ratio below 0.4 is often considered healthier.")
    st.sidebar.write("Higher credit scores and steady employment categories help.")

    with st.form("loan_form"):
        st.subheader("Applicant Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            applicant_income = st.number_input(
                "Applicant Income",
                min_value=0.0,
                step=1000.0,
                value=default_value("Applicant_Income", 50000.0),
                help="Total annual income of the main applicant.",
            )
            loan_amount = st.number_input(
                "Loan Amount",
                min_value=0.0,
                step=5000.0,
                value=default_value("Loan_Amount", 150000.0),
                help="Total principal requested.",
            )
        with c2:
            co_income = st.number_input(
                "Coapplicant Income",
                min_value=0.0,
                step=1000.0,
                value=default_value("Coapplicant_Income", 25000.0),
                help="Income from any co-borrower.",
            )
            savings = st.number_input(
                "Savings",
                min_value=0.0,
                step=5000.0,
                value=default_value("Savings", 20000.0),
                help="Liquid savings/reserves available.",
            )
        with c3:
            credit_score = st.slider(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=int(default_value("Credit_Score", 650)),
                step=1,
                help="Higher scores generally increase approval likelihood.",
            )
            dti_ratio = st.slider(
                "Debt-to-Income Ratio",
                min_value=0.0,
                max_value=2.5,
                value=round(default_value("DTI_Ratio", 0.4), 2),
                step=0.01,
                help="Monthly debt payments / monthly income.",
            )

        st.markdown("### Profile")
        c4, c5, c6 = st.columns(3)
        with c4:
            education = st.selectbox("Education Level", sorted_unique("Education_Level"))
            employment = st.selectbox("Employment Status", sorted_unique("Employment_Status"))
        with c5:
            marital = st.selectbox("Marital Status", sorted_unique("Marital_Status"))
            purpose = st.selectbox("Loan Purpose", sorted_unique("Loan_Purpose"))
        with c6:
            area = st.selectbox("Property Area", sorted_unique("Property_Area"))
            gender = st.selectbox("Gender", sorted_unique("Gender"))

        employer = st.selectbox("Employer Category", sorted_unique("Employer_Category"))

        submitted = st.form_submit_button("Check Loan Approval", use_container_width=True)

    if submitted:
        user_input = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": co_income,
            "Loan_Amount": loan_amount,
            "Savings": savings,
            "Credit_Score": credit_score,
            "DTI_Ratio": dti_ratio,
            "Education_Level": education,
            "Employment_Status": employment,
            "Marital_Status": marital,
            "Loan_Purpose": purpose,
            "Property_Area": area,
            "Gender": gender,
            "Employer_Category": employer,
        }

        features_df = preprocess_input(user_input, le, ohe, feature_cols)
        features_scaled = scaler.transform(features_df)

        prediction = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0][1] if hasattr(model, "predict_proba") else None

        col_pred, col_prob = st.columns([1, 2])
        with col_pred:
            if prediction == 1:
                st.success("Loan Approved")
            else:
                st.error("Loan Rejected")
        with col_prob:
            if prob is not None:
                st.metric(label="Approval Probability", value=f"{prob * 100:.2f}%")

        st.markdown("---")
        st.markdown(
            """
            <div class="card">
            <strong>Suggestions</strong>
            <ul style="margin: 0.5rem 0 0 1.1rem;">
                <li>Try lowering the debt-to-income ratio below 0.4 for stronger approval odds.</li>
                <li>Higher credit scores and stable employment categories generally improve outcomes.</li>
                <li>Keep loan amount reasonable relative to combined incomes and savings.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()