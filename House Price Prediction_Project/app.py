
import pickle
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

with open(MODEL_DIR / "linear_model.pkl", "rb") as file:
    linear_package = pickle.load(file)

with open(MODEL_DIR / "ann_model.pkl", "rb") as file:
    ann_package = pickle.load(file)

linear_model = linear_package["model"]
ann_model = ann_package["model"]
scaler_X = ann_package["scaler_X"]
scaler_y = ann_package["scaler_y"]

FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "condition",
    "grade",
    "house_age_at_sale"
]

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

header {
    background: transparent !important;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338ca);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 0;
}

.section-title {
    color: #172554;
    font-size: 21px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.result-card {
    background: linear-gradient(120deg, #172554, #4338ca);
    padding: 28px;
    border-radius: 18px;
    color: white;
    margin-top: 20px;
    text-align: center;
}

.result-card p {
    color: #dbeafe;
    font-size: 16px;
    margin-bottom: 8px;
}

.result-card h1 {
    color: white;
    font-size: 38px;
    margin: 0;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
}

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(120deg, #4338ca, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: #3730a3;
    color: white;
    border: none;
}

[data-testid="stSidebar"] {
    background-color: #eef2ff;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #334155;
    font-weight: 600;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding-top: 35px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1> House Price Prediction</h1>
    <p>Machine Learning Based House Price Estimation</p>
    <p>Enter property details to estimate its market price using trained ML models.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Model Settings")
    st.write("Choose a machine learning model for your prediction.")

    model_choice = st.selectbox(
        "Prediction Model",
        ["Tuned ANN (32,)", "Linear Regression"]
    )

    st.divider()

    st.markdown("### About the Models")
    st.write("**Tuned ANN (32,)**")
    st.caption("Artificial Neural Network with one hidden layer containing 32 neurons.")

    st.write("**Linear Regression**")
    st.caption("A traditional regression model used as a baseline.")

    st.divider()
    st.caption("Dataset: King County House Sales")

st.markdown('<div class="section-title"> Property Information</div>', unsafe_allow_html=True)
st.write("Provide the details of the house below.")

with st.form("house_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("####  House Details")
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=0.5, max_value=15.0, value=2.0, step=0.5)
        floors = st.number_input("Number of Floors", min_value=1.0, max_value=3.5, value=1.0, step=0.5)
        house_age = st.number_input("House Age (years)", min_value=0, max_value=200, value=30)

    with col2:
        st.markdown("####  Property Features")
        sqft_living = st.number_input("Living Area (sqft)", min_value=100, value=1800)
        sqft_lot = st.number_input("Lot Area (sqft)", min_value=100, value=5000)
        condition = st.selectbox("House Condition", [1, 2, 3, 4, 5], index=2)
        grade = st.selectbox("Construction Grade", list(range(1, 14)), index=6)

    submitted = st.form_submit_button("✨ Predict House Price")

if submitted:
    new_house = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "condition": condition,
        "grade": grade,
        "house_age_at_sale": house_age
    }], columns=FEATURES)

    linear_prediction = linear_model.predict(new_house)[0]

    new_house_scaled = scaler_X.transform(new_house)
    ann_prediction_scaled = ann_model.predict(new_house_scaled)

    ann_prediction = scaler_y.inverse_transform(
        ann_prediction_scaled.reshape(-1, 1)
    )[0, 0]

    if model_choice == "Linear Regression":
        selected_prediction = linear_prediction
    else:
        selected_prediction = ann_prediction

    st.markdown('<div class="section-title"> Prediction Results</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="result-card">
        <p>Estimated House Price using {model_choice}</p>
        <h1>${selected_prediction:,.2f}</h1>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Model Comparison")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Linear Regression",
            f"${linear_prediction:,.2f}"
        )

    with result_col2:
        st.metric(
            "Tuned ANN (32,)",
            f"${ann_prediction:,.2f}"
        )

    difference = abs(linear_prediction - ann_prediction)

    st.info(
        f"The difference between the two model predictions is "
        f"${difference:,.2f}."
    )

    st.caption(
        "These predictions are estimates based on historical King County "
        "housing data. They are not current market valuations."
    )

st.markdown("""
<div class="footer">
    House Price Prediction Project | Machine Learning
    <br>
    Models: Linear Regression and Artificial Neural Network
</div>
""", unsafe_allow_html=True)
