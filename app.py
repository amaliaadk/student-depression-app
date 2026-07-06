import streamlit as st
import pandas as pd
import joblib
import base64

model = joblib.load("model/best_model.pkl")
preprocessor = joblib.load("model/preprocessor.pkl")
best_model_name = joblib.load("model/best_model_name.pkl")

st.set_page_config(
    page_title="Student Depression Prediction",
    page_icon="🧠",
    layout="wide"
)

def img64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

tree = img64("img/tree.png")
person = img64("img/person.png")

st.html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

* {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background:
        radial-gradient(circle at 8% 10%, rgba(220, 185, 255, 0.55), transparent 26%),
        radial-gradient(circle at 96% 8%, rgba(255, 198, 230, 0.55), transparent 25%),
        radial-gradient(circle at 50% 100%, rgba(228, 211, 255, 0.40), transparent 30%),
        linear-gradient(135deg, #fff8ff 0%, #f7efff 45%, #eef7ff 100%);
}}

.block-container {{
    max-width: 1500px;
    padding-top: 1.1rem;
    padding-bottom: 1.7rem;
}}

[data-testid="stHeader"] {{
    background: rgba(255,255,255,0.78);
}}

.hero {{
    position: relative;
    background: rgba(255,255,255,0.94);
    border-radius: 34px;
    padding: 38px 44px 30px 44px;
    margin-bottom: 26px;
    min-height: 330px;
    box-shadow: 0 18px 46px rgba(92, 61, 130, 0.13);
    overflow: hidden;
}}

.hero::before {{
    content: "";
    position: absolute;
    top: -95px;
    left: -130px;
    width: 390px;
    height: 280px;
    background: rgba(215, 186, 255, 0.38);
    border-radius: 45%;
}}

.hero::after {{
    content: "";
    position: absolute;
    top: -95px;
    right: -95px;
    width: 360px;
    height: 275px;
    background: rgba(226, 194, 255, 0.42);
    border-radius: 50%;
}}

.tree {{
    position: absolute;
    left: 12px;
    top: 52px;
    width: 260px;
    z-index: 2;
}}

.sparkle-a {{
    position: absolute;
    left: 36%;
    top: 48px;
    color: #c9a1f5;
    font-size: 28px;
}}

.sparkle-b {{
    position: absolute;
    right: 30%;
    top: 68px;
    color: #c9a1f5;
    font-size: 28px;
}}

.circle {{
    position: absolute;
    right: 90px;
    top: 160px;
    color: #c9a1f5;
    opacity: 0.27;
    font-size: 76px;
}}

.hero-content {{
    position: relative;
    z-index: 5;
    text-align: center;
    padding-left: 210px;
    padding-right: 80px;
}}

.badge {{
    display: inline-block;
    background: #f0e4ff;
    color: #6b3db3;
    padding: 9px 24px;
    border-radius: 999px;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 16px;
}}

.hero-title {{
    color: #4b2e87;
    font-size: 54px;
    font-weight: 900;
    line-height: 1.04;
    margin-bottom: 12px;
    white-space: nowrap;
}}

.hero-subtitle {{
    color: #5f5470;
    font-size: 18px;
    line-height: 1.5;
    margin-bottom: 30px;
}}

.info-row {{
    display: flex;
    justify-content: center;
    gap: 24px;
}}

.info-card {{
    width: 285px;
    display: flex;
    align-items: flex-start;
    gap: 13px;
    background: #ffffff;
    border: 1px solid #eadcff;
    border-radius: 16px;
    padding: 16px 20px;
    text-align: left;
    box-shadow: 0 12px 28px rgba(118, 78, 158, 0.09);
}}

.info-icon-circle {{
    min-width: 42px;
    width: 42px;
    height: 42px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 19px;
    flex-shrink: 0;
}}

.icon-purple {{ background: #ece0ff; }}
.icon-pink {{ background: #ffe1ea; }}

.info-title {{
    color: #4d2e90;
    font-size: 15px;
    font-weight: 850;
    margin-bottom: 5px;
}}

.info-text {{
    color: #635971;
    font-size: 12.5px;
    line-height: 1.45;
}}

/* ---- FORCE both side panels to be identical, fixed height ---- */
div[data-testid="stHorizontalBlock"] {{
    align-items: stretch !important;
}}

div[data-testid="column"] {{
    display: flex !important;
    flex-direction: column !important;
}}

div[data-testid="column"] > div {{
    display: flex !important;
    flex-direction: column !important;
    flex: 1 1 auto !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: #ffffff !important;
    border: 1.3px solid #eadcff !important;
    border-radius: 22px !important;
    box-shadow: 0 18px 45px rgba(92, 61, 130, 0.13) !important;
    padding: 28px 30px 26px 30px !important;
    display: flex !important;
    flex-direction: column !important;
    min-height: 650px !important;
    height: 650px !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"] > div[data-testid="stVerticalBlock"] {{
    display: flex !important;
    flex-direction: column !important;
    height: 100% !important;
    flex: 1 1 auto !important;
}}

.main-title {{
    color: #5a33a3;
    font-size: 23px;
    font-weight: 900;
    margin-bottom: 16px;
}}

.result-depressed {{
    background: linear-gradient(135deg, #ffe5ee, #fff0f6);
    border-radius: 16px;
    padding: 24px 26px;
    color: #be1451;
    font-size: 25px;
    font-weight: 900;
    margin-bottom: 16px;
}}

.result-not {{
    background: linear-gradient(135deg, #e7fff7, #f1fffb);
    border-radius: 16px;
    padding: 24px 26px;
    color: #13785b;
    font-size: 25px;
    font-weight: 900;
    margin-bottom: 16px;
}}

.prob-wrap {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #bd1450;
    font-weight: 900;
    margin-top: 6px;
    margin-bottom: 10px;
}}

.prob-label {{
    font-size: 14.5px;
}}

.prob-num {{
    font-size: 27px;
}}

.custom-progress {{
    width: 100%;
    height: 12px;
    background: #f2eef7;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 20px;
}}

.custom-progress-fill {{
    height: 100%;
    background: #d91b68;
    border-radius: 999px;
}}

.note-box {{
    background: #fff3d8;
    border: 1px solid #ffdca0;
    color: #765311;
    padding: 17px 19px;
    border-radius: 16px;
    font-size: 13.5px;
    line-height: 1.6;
    margin-top: 4px;
}}

.person {{
    display: block;
    width: 100%;
    max-width: 400px;
    margin: 0 auto;
}}

.person-wrap {{
    margin-top: auto;
    display: flex;
    justify-content: center;
    align-items: flex-end;
    flex: 1 1 auto;
}}

.footer-para {{
    text-align: center;
    max-width: 720px;
    margin: 26px auto 16px auto;
    color: #5d4b82;
    font-size: 15.5px;
    line-height: 1.6;
}}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label {{
    color: #5a33a3 !important;
    font-weight: 850 !important;
    font-size: 12.5px !important;
}}

.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {{
    border: 1.4px solid #d8bfff !important;
    border-radius: 11px !important;
    background-color: #ffffff !important;
    min-height: 42px !important;
}}

.stButton > button {{
    width: 100%;
    background: linear-gradient(90deg, #7a3fc8, #52249a);
    color: white;
    border: none;
    border-radius: 13px;
    padding: 14px;
    font-weight: 900;
    font-size: 16.5px;
    margin-top: 18px;
}}

.stButton > button:hover {{
    background: linear-gradient(90deg, #6a32b8, #431c83);
    color: white;
}}

div[data-testid="stVerticalBlock"] {{
    gap: 0.48rem;
}}
</style>
""")

st.html(f"""
<div class="hero">
    <img src="data:image/png;base64,{tree}" class="tree">
    <div class="sparkle-a">✦</div>
    <div class="sparkle-b">✧</div>
    <div class="circle">○</div>

    <div class="hero-content">
        <div class="badge">🧠 Mental Health Matters</div>
        <div class="hero-title">Student Depression Prediction</div>
        <div class="hero-subtitle">
            Aplikasi prediksi depresi mahasiswa berdasarkan faktor akademik,<br>
            gaya hidup, dan kondisi personal.
        </div>

        <div class="info-row">
            <div class="info-card">
                <div class="info-icon-circle icon-purple">🛡️</div>
                <div>
                    <div class="info-title">Privasi Terjaga</div>
                    <div class="info-text">Data yang Anda masukkan aman dan tidak disimpan.</div>
                </div>
            </div>
            <div class="info-card">
                <div class="info-icon-circle icon-pink">🎯</div>
                <div>
                    <div class="info-title">Prediksi Akurat</div>
                    <div class="info-text">Menggunakan model machine learning terbaik untuk hasil optimal.</div>
                </div>
            </div>
            <div class="info-card">
                <div class="info-icon-circle icon-purple">💜</div>
                <div>
                    <div class="info-title">Peduli Kesehatan Mental</div>
                    <div class="info-text">Gunakan hasil ini sebagai langkah awal memahami diri.</div>
                </div>
            </div>
        </div>
    </div>
</div>
""")

left, right = st.columns([1.78, 1], gap="medium")

with left:
    with st.container(border=True):
        st.html('<div class="main-title">📐 Masukkan Data Anda</div>')

        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("👥 Gender", ["Male", "Female"])
        with b:
            age = st.number_input("🗓️ Age", 15, 40, 24, step=1)
        with c:
            academic_pressure = st.slider("📈 Academic Pressure", 0, 5, 3)

        d, e, f = st.columns(3)
        with d:
            study_satisfaction = st.slider("😊 Study Satisfaction", 0, 5, 3)
        with e:
            sleep_duration = st.selectbox(
                "🌙 Sleep Duration",
                ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"]
            )
        with f:
            dietary_habits = st.selectbox(
                "🍽️ Dietary Habits",
                ["Healthy", "Moderate", "Unhealthy"]
            )

        g, h, i = st.columns(3)
        with g:
            suicidal_thoughts = st.selectbox(
                "🧠 Have you ever had suicidal thoughts ?",
                ["Yes", "No"]
            )
        with h:
            study_hours = st.number_input("📖 Study Hours", 0, 24, 6, step=1)
        with i:
            financial_stress = st.slider("💸 Financial Stress", 0, 5, 3)

        j, _, _ = st.columns(3)
        with j:
            family_history = st.selectbox(
                "👨‍👩‍👧 Family History of Mental Illness",
                ["Yes", "No"]
            )

        st.html('<div style="margin-top:auto;"></div>')
        predict_button = st.button("🧠 PREDICT NOW ➜")

with right:
    with st.container(border=True):
        st.html('<div class="main-title">📊 Prediction Result</div>')

        if predict_button:
            input_data = pd.DataFrame({
                "Gender": [gender],
                "Age": [age],
                "Academic Pressure": [academic_pressure],
                "Study Satisfaction": [study_satisfaction],
                "Sleep Duration": [sleep_duration],
                "Dietary Habits": [dietary_habits],
                "Have you ever had suicidal thoughts ?": [suicidal_thoughts],
                "Study Hours": [study_hours],
                "Financial Stress": [financial_stress],
                "Family History of Mental Illness": [family_history]
            })

            input_processed = preprocessor.transform(input_data)
            prediction = model.predict(input_processed)[0]
            probability = model.predict_proba(input_processed)[0][1]

            if prediction == 1:
                st.html('<div class="result-depressed">😟 POTENTIALLY DEPRESSED</div>')
            else:
                st.html('<div class="result-not">😊 NOT DEPRESSED</div>')

            st.html(f"""
            <div class="prob-wrap">
                <div class="prob-label">Depression Probability</div>
                <div class="prob-num">{probability:.2%}</div>
            </div>
            <div class="custom-progress">
                <div class="custom-progress-fill" style="width: {probability * 100}%;"></div>
            </div>
            """)

        else:
            st.html("""
            <div class="result-not">💜 RESULT WILL APPEAR HERE</div>
            <div class="prob-wrap">
                <div class="prob-label">Depression Probability</div>
                <div class="prob-num">0.00%</div>
            </div>
            <div class="custom-progress">
                <div class="custom-progress-fill" style="width: 0%;"></div>
            </div>
            """)

        st.html("""
        <div class="note-box">
            💡 <b>Catatan Penting</b><br><br>
            • Hasil ini hanya prediksi machine learning dan tidak dapat menggantikan diagnosis profesional.<br>
            • Jika Anda merasa membutuhkan bantuan, jangan ragu berkonsultasi dengan psikolog atau profesional kesehatan mental.
        </div>
        """)

        st.html(f'<div class="person-wrap"><img src="data:image/png;base64,{person}" class="person"></div>')

st.html("""
<div class="footer-para">
    🧠 <b>Ingat:</b> Kesehatan mental sama pentingnya dengan kesehatan fisik.
    Jaga diri, peduli diri, dan jangan ragu untuk meminta bantuan. 💜
</div>
""")