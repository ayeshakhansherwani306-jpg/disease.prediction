
import streamlit as st
import joblib
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="AI Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f8f7ff, #effafa);
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #5635a5, #168c91);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(60, 50, 130, 0.15);
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    color: #eeeeff;
    font-size: 16px;
}

.section-title {
    color: #44327e;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

[data-testid="stCheckbox"] {
    background: white;
    padding: 13px 15px;
    border: 1px solid #e6e1f3;
    border-radius: 12px;
    margin-bottom: 10px;
}

[data-testid="stCheckbox"]:hover {
    border-color: #7655bd;
}

.stButton > button {
    background: linear-gradient(100deg, #6444ae, #168c91);
    color: white;
    border: none;
    border-radius: 12px;
    height: 50px;
    font-size: 17px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    color: white;
    border: 1px solid #6444ae;
}

.result-card {
    background: #e7f8f4;
    border-left: 5px solid #168c91;
    padding: 22px;
    border-radius: 13px;
    margin-top: 20px;
    color: #145c58;
}

.footer {
    text-align: center;
    color: #77738a;
    font-size: 13px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


# Load ML Model
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")


# Header
st.markdown("""
<div class="hero">
    <h1>🩺 AI Disease Prediction</h1>
    <p>Smart symptom analysis powered by Machine Learning</p>
    <p>Select your symptoms below to get a model-generated prediction.</p>
</div>
""", unsafe_allow_html=True)


# Symptoms Section
st.markdown(
    '<div class="section-title">Select Your Symptoms</div>',
    unsafe_allow_html=True
)

st.write("Choose all symptoms that apply.")

symptom_names = [
    "Fever",
    "Cough",
    "Headache",
    "Fatigue",
    "Nausea",
    "Vomiting",
    "Diarrhea",
    "Rash",
    "Joint Pain",
    "Shortness of Breath"
]

symptoms = []

# Two-column layout
col1, col2 = st.columns(2)

for i, symptom in enumerate(symptom_names):
    if i % 2 == 0:
        with col1:
            symptoms.append(st.checkbox(symptom, key=symptom))
    else:
        with col2:
            symptoms.append(st.checkbox(symptom, key=symptom))


# Selected Symptoms Count
selected_count = sum(symptoms)

st.markdown("---")

st.markdown(
    f"**Selected Symptoms:** {selected_count} / 10"
)


# Prediction Button
if st.button("🔍 Predict Disease", use_container_width=True):

    if selected_count == 0:
        st.warning("Please select at least one symptom.")

    else:
        data = np.array(
            [int(s) for s in symptoms]
        ).reshape(1, -1)

        data = scaler.transform(data)

        prediction = model.predict(data)

        st.markdown(f"""
        <div class="result-card">
            <h3>✅ Prediction Result</h3>
            <h2>{prediction[0]}</h2>
            <p>Your selected symptoms have been processed by the
            Machine Learning model.</p>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "This is an AI-generated prediction, not a medical diagnosis. "
            "Consult a qualified healthcare professional for medical advice."
        )


# Footer
st.markdown("""
<div class="footer">
    AI Disease Prediction System | Powered by Machine Learning
</div>
""", unsafe_allow_html=True)

