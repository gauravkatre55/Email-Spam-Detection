import os
import re
import joblib
import streamlit as st

# =====================================
# PAGE CONFIGURATION
# =====================================
st.set_page_config(
    page_title="SpamGuard AI | Email Detection",
    page_icon="🛡️",
    layout="wide"
)

# =====================================
# CSS
# =====================================
st.markdown("""
<style>
.stApp {
    background:
        linear-gradient(rgba(5, 12, 28, 0.90), rgba(5, 12, 28, 0.94)),
        url("https://images.unsplash.com/photo-1518770660439-4636190af475");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    color: #f8fafc;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(120deg, rgba(30,64,175,.96), rgba(37,99,235,.90), rgba(8,145,178,.90));
    padding: 34px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 26px;
    box-shadow: 0 10px 35px rgba(0,0,0,.35);
    border: 1px solid rgba(255,255,255,.16);
}
.hero h1 { color: #fff; font-size: 40px; margin: 0 0 8px 0; }
.hero p { color: #dbeafe; margin: 5px 0; }
.card {
    background: rgba(15,23,42,.86);
    border: 1px solid rgba(148,163,184,.25);
    border-radius: 17px;
    padding: 22px;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,.20);
}
.card h3 { color: #7dd3fc; margin-top: 0; }
.metric-value { color: #fff; font-size: 25px; font-weight: 750; }
.muted { color: #cbd5e1; }
.result {
    padding: 23px;
    border-radius: 16px;
    margin-top: 18px;
    text-align: center;
}
.spam { background: rgba(127,29,29,.55); border: 1px solid #f87171; }
.ham { background: rgba(20,83,45,.55); border: 1px solid #4ade80; }
div.stButton > button, div.stFormSubmitButton > button {
    width: 100%;
    min-height: 3rem;
    border-radius: 10px;
    border: 0;
    background: linear-gradient(90deg,#2563eb,#0891b2);
    color: white;
    font-weight: 700;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    color: white;
    border: 0;
    background: #1d4ed8;
}
.stTextArea textarea {
    background: #f8fafc;
    color: #0f172a;
    border-radius: 10px;
}
.footer {
    text-align: center;
    color: #cbd5e1;
    padding: 18px 0;
    border-top: 1px solid rgba(255,255,255,.15);
}
</style>
""", unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================
@st.cache_resource
def load_model():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

def clean_text(text):
    """Keep preprocessing consistent with train.py."""
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =====================================
# HEADER - st.html renders HTML directly
# =====================================
st.html("""
<div class="hero">
    <h1>🛡️ SpamGuard AI</h1>
    <p><strong>INTELLIGENT EMAIL SPAM DETECTION SYSTEM</strong></p>
    <p>Machine Learning&nbsp; | &nbsp;Natural Language Processing&nbsp; | &nbsp;AI</p>
</div>
""")

# =====================================
# CHECK MODEL FILES
# =====================================
missing = [
    file for file in ("spam_model.pkl", "tfidf_vectorizer.pkl")
    if not os.path.isfile(file)
]
if missing:
    st.error("Missing model file(s): " + ", ".join(missing))
    st.info("Run `python train.py` from your Email-Spam-Detection project folder.")
    st.stop()

try:
    model, vectorizer = load_model()
except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()

# =====================================
# TOP METRIC CARDS
# =====================================
m1, m2, m3 = st.columns(3)

with m1:
    st.html("""
    <div class="card">
        <h3>🧠 ML MODEL</h3>
        <div class="metric-value">Logistic Regression</div>
        <p class="muted">Supervised learning</p>
    </div>
    """)

with m2:
    st.html("""
    <div class="card">
        <h3>📊 TEST ACCURACY</h3>
        <div class="metric-value" style="color:#4ade80;">97.70%</div>
        <p class="muted">Measured on the held-out test set</p>
    </div>
    """)

with m3:
    st.html("""
    <div class="card">
        <h3>📩 DATASET</h3>
        <div class="metric-value">5,865</div>
        <p class="muted">Email records after cleaning</p>
    </div>
    """)

# =====================================
# MAIN DASHBOARD
# =====================================
left, right = st.columns([1.65, 1], gap="large")

with left:
    st.html("""
    <div class="card">
        <h3>📧 Email Security Analyzer</h3>
        <p class="muted">Paste an email message below. The trained model will classify its content.</p>
    </div>
    """)

    with st.form("email_analysis_form"):
        email_text = st.text_area(
            "EMAIL CONTENT",
            height=230,
            placeholder="Paste the email subject and message here..."
        )
        submitted = st.form_submit_button("🔍 ANALYZE EMAIL")

    if submitted:
        if not email_text.strip():
            st.warning("Please enter an email message.")
        else:
            cleaned = clean_text(email_text)
            if not cleaned:
                st.warning("Please enter meaningful text for analysis.")
            else:
                try:
                    features = vectorizer.transform([cleaned])
                    prediction = model.predict(features)[0]
                    probabilities = model.predict_proba(features)[0]
                    predicted_index = list(model.classes_).index(prediction)
                    confidence = float(probabilities[predicted_index]) * 100

                    if str(prediction).lower() == "spam":
                        st.html(f"""
                        <div class="result spam">
                            <h2 style="color:#fca5a5;">🚨 SPAM EMAIL DETECTED</h2>
                            <h3 style="color:white;">Confidence: {confidence:.2f}%</h3>
                            <p style="color:#fee2e2;">The model classified this message as spam.</p>
                        </div>
                        """)
                    else:
                        st.html(f"""
                        <div class="result ham">
                            <h2 style="color:#86efac;">✅ LEGITIMATE EMAIL</h2>
                            <h3 style="color:white;">Confidence: {confidence:.2f}%</h3>
                            <p style="color:#dcfce7;">The model classified this message as ham.</p>
                        </div>
                        """)
                    st.caption(
                        "Confidence is the model's estimated probability, not a guarantee "
                        "that an email or its links are safe."
                    )
                except Exception as error:
                    st.error(f"Prediction failed: {error}")

with right:
    st.html("""
    <div class="card">
        <h3>⚙️ TECHNOLOGY STACK</h3>
        <p class="muted">🐍 Python</p>
        <p class="muted">📚 Scikit-learn</p>
        <p class="muted">🧮 TF-IDF Vectorization</p>
        <p class="muted">🤖 Logistic Regression</p>
        <p class="muted">🌐 Streamlit</p>
        <p class="muted">💾 Joblib</p>
    </div>
    """)

    st.html("""
    <div class="card">
        <h3>🔍 HOW IT WORKS</h3>
        <p class="muted">01 &nbsp; Enter email content</p>
        <p class="muted">02 &nbsp; Clean the text</p>
        <p class="muted">03 &nbsp; Convert text using TF-IDF</p>
        <p class="muted">04 &nbsp; Classify with Logistic Regression</p>
        <p class="muted">05 &nbsp; Display prediction</p>
    </div>
    """)

    st.html("""
    <div class="card">
        <h3>🛡️ SECURITY NOTE</h3>
        <p class="muted">This application demonstrates machine-learning-based spam classification. Always verify suspicious senders and links independently.</p>
    </div>
    """)

# =====================================
# FOOTER
# =====================================
st.html("""
<div class="footer">
    <h4 style="color:#7dd3fc;">🛡️ SpamGuard AI</h4>
    <p>Email Spam Detection Using Machine Learning</p>
    <p>Developed by Gaurav Katre</p>
</div>
""")
