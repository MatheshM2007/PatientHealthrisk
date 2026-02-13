import streamlit as st
import pandas as pd
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Patient Health Predictor",
    page_icon="🩺",
    layout="wide"
)

# ---------------- Load Model & Data ----------------
@st.cache_resource
def load_model():
    return joblib.load("lasso_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("patient_health_data.csv")

model = load_model()
data = load_data()

# Target column (last column)
TARGET = data.columns[-1]
X = data.drop(columns=[TARGET])

# ---------------- Header ----------------
st.title("🩺 Patient Health Risk Prediction")
st.write("### Lasso Regression Based System")

# ---------------- Sidebar Inputs ----------------
st.sidebar.header("Enter Patient Details")

input_dict = {}

for col in X.columns:
    if col == "smoking_status":
        val = st.sidebar.selectbox(col, ["No", "Yes"])
        input_dict[col] = 1 if val == "Yes" else 0
    else:
        input_dict[col] = st.sidebar.number_input(
            col,
            value=float(data[col].mean())
        )

# Convert to DataFrame in correct order
input_data = pd.DataFrame([input_dict])
input_data = input_data[X.columns]

# ---------------- Risk Level Function ----------------
def get_risk_level(score):
    if score < 33:
        return "Low Risk", "green"
    elif score < 66:
        return "Medium Risk", "orange"
    else:
        return "High Risk", "red"

# ---------------- Prediction ----------------
st.subheader("Prediction Result")

if st.sidebar.button("Predict"):
    prediction = model.predict(input_data)[0]

    risk_text, color = get_risk_level(prediction)

    st.markdown(
        f"""
        <div style="
            background-color:{color};
            padding:20px;
            border-radius:10px;
            color:white;
            font-size:24px;
            text-align:center;">
            Risk Score: {prediction:.2f}<br>
            Health Status: {risk_text}
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------- Footer ----------------
st.markdown("---")
st.caption("Developed using Streamlit | Lasso Regression")
