import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Pure Premium Predictor", layout="wide")
st.title("Insurance Pure Premium Predictor")
st.caption("TweedieRegressor (power=1.9) trained on freMTPL2")

# Load model
@st.cache_resource
def load_model():
    return joblib.load('tweedie_pure_premium.pkl')

model = load_model()

st.subheader("Policy Features")

col1, col2, col3 = st.columns(3)

with col1:
    driv_age = st.slider("Driver Age", 18, 100, 40)
    veh_age = st.slider("Vehicle Age", 0, 40, 5)
    veh_power = st.slider("Vehicle Power", 4, 15, 6)
    bonus_malus = st.slider("Bonus-Malus", 50, 230, 100)

with col2:
    density = st.number_input("Density (inhabitants/km²)", 1, 30000, 500)
    exposure = st.slider("Exposure (years)", 0.1, 1.0, 1.0, 0.05)
    veh_gas = st.selectbox("Fuel Type", ["Regular", "Diesel"])
    area = st.selectbox("Area", ["A", "B", "C", "D", "E", "F"])

with col3:
    # Common VehBrand and Region values — adjust if your training data used different levels
    veh_brand = st.selectbox("Vehicle Brand", 
                             ["B1", "B2", "B3", "B4", "B5", "B6", "B10", "B11", "B12", "B13", "B14"])
    region = st.selectbox("Region", 
                          ["R11", "R21", "R22", "R24", "R25", "R26", "R31", "R41", "R42", 
                           "R43", "R52", "R53", "R54", "R72", "R73", "R74", "R82", "R83", "R91", "R93", "R94"])

st.divider()

if st.button("Calculate Pure Premium", type="primary"):
    input_data = pd.DataFrame([{
        'VehPower': veh_power,
        'VehAge': veh_age,
        'DrivAge': driv_age,
        'BonusMalus': bonus_malus,
        'Density': density,
        'Exposure': exposure,
        'Area': area,
        'VehBrand': veh_brand,
        'VehGas': veh_gas,
        'Region': region
    }])

    prediction = model.predict(input_data)[0]
    prediction = max(prediction, 0)  # safety clip

    st.success(f"**Predicted Pure Premium: €{prediction:,.2f}**")
    st.info("This is the expected claim cost per unit of exposure before expenses and profit loading.")

with st.expander("About this model"):
    st.write("""
    - **Model**: TweedieRegressor (power=1.9, tuned alpha)
    - **Target**: Pure Premium = ClaimAmount / Exposure
    - **Why Tweedie?** Handles zero-inflated, right-skewed claim data (Poisson-Gamma mixture)
    - **Note**: Category levels for VehBrand and Region should match those seen during training.
    """)