import streamlit as st
import pandas as pd
import pickle
import os

# ---------------- Page Settings ----------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.stButton>button {
    width: 100%;
    background-color: #0E6EFD;
    color: white;
    border-radius: 10px;
    height: 50px;
    font-size: 18px;
}
h1 {
    text-align: center;
    color: #0E6EFD;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Sidebar ----------------
st.sidebar.title("📋 About Project")
st.sidebar.info("""
**Loan Approval Prediction System**

This project predicts whether a loan will be Approved or Rejected using Machine Learning.

**Developed by:**
Shubhi Tiwari & Shashwat Pandey
BCA Student
""")

# ---------------- Title ----------------
st.title("🏦 Loan Approval Prediction System")
st.write("Fill in the applicant details below and click **Predict**.")

# ---------------- Load Model ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "model", "loan_model.pkl")

model = pickle.load(open(MODEL_PATH, "rb"))

# ---------------- Input Fields ----------------
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

income = st.number_input("Applicant Income", min_value=0)
co_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Amount Term", min_value=0, value=360)
credit = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# ---------------- Encoding ----------------
gender = 1 if gender == "Male" else 0
married = 1 if married == "Yes" else 0
dependents = 3 if dependents == "3+" else int(dependents)
education = 0 if education == "Graduate" else 1
self_employed = 1 if self_employed == "Yes" else 0

if property_area == "Urban":
    property_area = 2
elif property_area == "Semiurban":
    property_area = 1
else:
    property_area = 0

# ---------------- Prediction ----------------
if st.button("Predict Loan Status"):

    data = pd.DataFrame([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        income,
        co_income,
        loan_amount,
        loan_term,
        credit,
        property_area
    ]], columns=[
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area"
    ])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.balloons()
        st.success("🎉 Congratulations! Loan Approved.")
    else:
        st.error("❌ Sorry! Loan Rejected.")

# ---------------- Footer ----------------
st.markdown("---")
st.markdown(
    "<center>Made with 😊 by <b>Shubhi Tiwari & Shashwat Pandey</b></center>",
    unsafe_allow_html=True
)