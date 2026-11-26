
import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Page title
st.title("Diabetes Prediction System")
st.write("Enter patient details to predict diabetes.")

# Input fields
Pregnancies = st.number_input("Pregnancies", min_value=0, value=1)
Glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
BloodPressure = st.number_input("Blood Pressure", min_value=0.0, value=70.0)
SkinThickness = st.number_input("Skin Thickness", min_value=0.0, value=20.0)
Insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
BMI = st.number_input("BMI", min_value=0.0, value=25.0)
DiabetesPedigreeFunction = st.number_input(
    "Diabetes Pedigree Function", min_value=0.0, value=0.5
)
Age = st.number_input("Age", min_value=1, value=30)

# Prediction
if st.button("Predict Diabetes"):

    input_data = pd.DataFrame([{
        'Pregnancies': Pregnancies,
        'Glucose': Glucose,
        'BloodPressure': BloodPressure,
        'SkinThickness': SkinThickness,
        'Insulin': Insulin,
        'BMI': BMI,
        'DiabetesPedigreeFunction': DiabetesPedigreeFunction,
        'Age': Age
    }])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error("Prediction: Diabetes")
    else:
        st.success("Prediction: No Diabetes")

    st.write(f"Diabetes Probability: {probability * 100:.2f}%")
