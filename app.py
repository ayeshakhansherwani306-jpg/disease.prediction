import streamlit as st
import joblib
import numpy as np

st.title("🩺 Disease Prediction Tool")

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

symptoms = [
    st.checkbox("Fever"),
    st.checkbox("Cough"),
    st.checkbox("Headache"),
    st.checkbox("Fatigue"),
    st.checkbox("Nausea"),
    st.checkbox("Vomiting"),
    st.checkbox("Diarrhea"),
    st.checkbox("Rash"),
    st.checkbox("Joint Pain"),
    st.checkbox("Shortness of Breath")
]

if st.button("Predict Disease"):
    data = np.array([int(s) for s in symptoms]).reshape(1, -1)
    data = scaler.transform(data)
    prediction = model.predict(data)
    st.success(f"Predicted Disease: {prediction[0]}")
