import streamlit as st
import pandas as pd
import joblib
import os

# =========================
# 📍 Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "..", "features.pkl")

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

# =========================
# 🎨 Page Config
# =========================
st.set_page_config(page_title="AI Predictor", page_icon="💜", layout="wide")

# =========================
# 💅 UI Style (Final Version 💣)
# =========================
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: white;
}

/* Title */
.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #ff4df0;
    text-shadow: 0 0 25px #ff4df0;
}

/* Card */
.block {
    background: rgba(255,255,255,0.08);
    padding: 30px;
    border-radius: 20px;
    backdrop-filter: blur(15px);
    box-shadow: 0px 0px 30px rgba(255,77,240,0.4);
}

/* 🔥 Labels (واضحة جدًا) */
label {
    color: #ffffff !important;
    font-size: 18px !important;
    font-weight: bold !important;
}

/* Slider track */
.stSlider > div {
    background: #1e1e2f;
    padding: 10px;
    border-radius: 12px;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #ff4df0, #8f00ff);
    color: white;
    font-size: 18px;
    border-radius: 12px;
    height: 50px;
    font-weight: bold;
    border: none;
    box-shadow: 0px 0px 15px rgba(255,77,240,0.6);
}

.stButton>button:hover {
    background: linear-gradient(90deg, #8f00ff, #ff4df0);
    transform: scale(1.05);
}

/* Result box */
.result {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =========================
# 🏷️ Title
# =========================
st.markdown('<p class="title">💜 AI Student Predictor</p>', unsafe_allow_html=True)

st.markdown('<div class="block">', unsafe_allow_html=True)

# =========================
# 🎯 Inputs
# =========================
col1, col2 = st.columns(2)

with col1:
    studytime = st.slider("📚 Study Time (1-4)", 1, 4, 2, key="study")
    failures = st.slider("❌ Failures", 0, 5, 0, key="fail")
    absences = st.slider("🚫 Absences", 0, 30, 5, key="abs")

with col2:
    G1 = st.slider("📝 First Grade (G1)", 0, 20, 10, key="g1")
    G2 = st.slider("📝 Second Grade (G2)", 0, 20, 10, key="g2")

st.markdown('</div>', unsafe_allow_html=True)

# =========================
# 🚀 Prediction
# =========================
if st.button("🚀 Predict Now", use_container_width=True):

    data = pd.DataFrame([[studytime, failures, absences, G1, G2]],
                        columns=features)

    prediction = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.markdown(f"""
        <div class="result" style="background:#1f3d2b; color:#4ade80;">
            ✅ PASS <br>
            Confidence: {prob*100:.2f}%
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result" style="background:#3d1f2b; color:#f87171;">
            ❌ FAIL <br>
            Confidence: {(1-prob)*100:.2f}%
        </div>
        """, unsafe_allow_html=True)

# =========================
# Footer
# =========================
st.markdown("---")
st.caption("💜 Powered by AI + Streamlit")