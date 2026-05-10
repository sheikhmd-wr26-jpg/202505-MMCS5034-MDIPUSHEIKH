# ============================================================
# MMCS5034 Special Topics – Parkinson's Disease Detection App
# Student: [Md Dipu Sheikh]
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Parkinson's Detector | MMCS5034",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1, h2, h3 {
    font-family: 'DM Serif Display', serif !important;
}
code, .stCode {
    font-family: 'DM Mono', monospace !important;
}

/* Dark teal medical theme */
:root {
    --primary: #0d7377;
    --accent:  #14a085;
    --bg-dark: #0b1e2d;
    --card:    #112233;
    --text:    #e8f4f8;
    --muted:   #7aafc0;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0b1e2d 0%, #0f2a3a 60%, #0b1e2d 100%);
    color: var(--text);
}
[data-testid="stSidebar"] {
    background: #091929 !important;
    border-right: 1px solid #1a3a50;
}
[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

.metric-card {
    background: linear-gradient(135deg, #112233, #0d2d40);
    border: 1px solid #1a4a60;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(13,115,119,0.15);
}
.metric-card h2 { font-size: 2.4rem; color: #14a085; margin: 0; }
.metric-card p  { color: #7aafc0; margin: 4px 0 0; font-size: 0.85rem; letter-spacing: 0.08em; text-transform: uppercase; }

.hero-box {
    background: linear-gradient(120deg, #0d7377 0%, #14a085 50%, #0d7377 100%);
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-box::after {
    content: "🧠";
    position: absolute;
    right: 36px; top: 50%;
    transform: translateY(-50%);
    font-size: 5rem;
    opacity: 0.25;
}
.hero-box h1 { color: #fff; font-size: 2.2rem; margin: 0; }
.hero-box p  { color: rgba(255,255,255,0.82); margin: 8px 0 0; font-size: 1.05rem; }

.result-positive {
    background: linear-gradient(135deg, #3a0f0f, #5c1a1a);
    border: 1px solid #c0392b;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}
.result-negative {
    background: linear-gradient(135deg, #0f2a1e, #1a4a30);
    border: 1px solid #27ae60;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}
.result-positive h2 { color: #e74c3c; }
.result-negative h2 { color: #2ecc71; }

.section-tag {
    display: inline-block;
    background: rgba(13,115,119,0.25);
    border: 1px solid #0d7377;
    border-radius: 20px;
    padding: 3px 14px;
    font-size: 0.78rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #14a085;
    margin-bottom: 10px;
}

.stButton > button {
    background: linear-gradient(135deg, #0d7377, #14a085) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.6rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(20,160,133,0.4) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load & Cache Data ────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("parkinsons.data")
    except FileNotFoundError:
        st.error("❌ `parkinsons.data` not found. Please place it in the same folder as `app.py`.")
        st.stop()
    return df


@st.cache_resource
def train_models(df):
    X = df.drop(["name", "status"], axis=1)
    y = df["status"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    rf  = RandomForestClassifier(n_estimators=200, random_state=42)
    svm = SVC(kernel="rbf", C=10, gamma=0.01, probability=True, random_state=42)
    rf.fit(X_train, y_train)
    svm.fit(X_train, y_train)

    rf_acc  = accuracy_score(y_test, rf.predict(X_test))
    svm_acc = accuracy_score(y_test, svm.predict(X_test))

    return rf, svm, scaler, X_test, y_test, rf_acc, svm_acc, list(X.columns)


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    try:
        st.image("parkinson.jpg", use_container_width=True)
    except Exception:
        st.markdown("🧠")

    st.markdown("## Navigation")
    page = st.radio("", ["🏠 Home", "📊 Data Explorer", "🤖 Predict", "📈 Model Performance"])
    st.markdown("---")
    st.markdown("""
**About this App**

Detects Parkinson's disease using biomedical voice measurements.

*Dataset:* UCI ML Repository  
*Features:* 22 voice attributes  
*Algorithms:* Random Forest · SVM
    """)
    st.markdown("---")
    st.caption("MMCS5034 · Special Topics in AI/ML  \n[Md Dipu Sheikh] · 2025")


# ── Load data & train ────────────────────────────────────────
df = load_data()
rf, svm, scaler, X_test, y_test, rf_acc, svm_acc, feature_cols = train_models(df)


# ════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class="hero-box">
        <h1>Parkinson's Disease Detector</h1>
        <p>AI-powered early detection using biomedical voice measurements &amp; machine learning</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    total    = len(df)
    positive = df["status"].sum()
    negative = total - positive

    with col1:
        st.markdown(f'<div class="metric-card"><h2>{total}</h2><p>Total Samples</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{positive}</h2><p>Parkinson\'s +ve</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h2>{negative}</h2><p>Healthy</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h2>{len(feature_cols)}</h2><p>Voice Features</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-tag">How It Works</div>', unsafe_allow_html=True)
    st.markdown("### Detection Pipeline")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
**🎙️ Voice Recording**  
Biomedical voice measurements are captured — including fundamental frequencies, jitter, shimmer, and noise ratios.
        """)
    with c2:
        st.markdown("""
**⚙️ Feature Extraction**  
22 acoustic features are extracted and normalised using Standard Scaler for consistent model input.
        """)
    with c3:
        st.markdown("""
**🤖 ML Classification**  
Random Forest and SVM models analyse the features and output a Parkinson's probability score.
        """)

    st.markdown("---")
    st.markdown('<div class="section-tag">Key Features</div>', unsafe_allow_html=True)
    st.markdown("### Top Predictive Voice Attributes")
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False).head(8)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#0b1e2d")
    ax.set_facecolor("#112233")
    bars = ax.barh(importances.index[::-1], importances.values[::-1],
                   color=["#14a085" if i % 2 == 0 else "#0d7377" for i in range(len(importances))])
    ax.set_xlabel("Importance", color="#7aafc0")
    ax.tick_params(colors="#7aafc0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a4a60")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown("## 📊 Data Explorer")
    st.markdown('<div class="section-tag">Raw Dataset</div>', unsafe_allow_html=True)

    rows = st.slider("Rows to display", 5, 50, 10)
    st.dataframe(df.head(rows), use_container_width=True)

    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().T.style.background_gradient(cmap="YlGnBu"), use_container_width=True)

    st.markdown("### Class Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    fig.patch.set_facecolor("#0b1e2d")
    for ax in axes:
        ax.set_facecolor("#112233")

    counts = df["status"].value_counts()
    axes[0].pie(counts, labels=["Parkinson's", "Healthy"], autopct="%1.1f%%",
                colors=["#e74c3c", "#14a085"], startangle=90,
                textprops={"color": "#e8f4f8"})
    axes[0].set_title("Class Split", color="#7aafc0")

    axes[1].bar(["Parkinson's", "Healthy"], [counts[1], counts[0]],
                color=["#e74c3c", "#14a085"], edgecolor="#1a4a60")
    axes[1].set_ylabel("Count", color="#7aafc0")
    axes[1].tick_params(colors="#7aafc0")
    for spine in axes[1].spines.values():
        spine.set_edgecolor("#1a4a60")
    axes[1].set_title("Bar Chart", color="#7aafc0")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("### Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#0b1e2d")
    ax.set_facecolor("#112233")
    corr = df.drop("name", axis=1).corr()
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, linewidths=0.3,
                linecolor="#0b1e2d", annot=False, cbar_kws={"shrink": 0.8})
    ax.tick_params(colors="#7aafc0", labelsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ════════════════════════════════════════════════════════════
elif page == "🤖 Predict":
    st.markdown("## 🤖 Predict Parkinson's Disease")
    st.markdown("Adjust the voice feature sliders below and click **Run Prediction**.")

    model_choice = st.radio("Choose Model", ["Random Forest", "SVM"], horizontal=True)

    st.markdown("---")

    # Group features into columns for better UX
    input_vals = {}
    cols_per_row = 3
    feature_groups = [feature_cols[i:i+cols_per_row] for i in range(0, len(feature_cols), cols_per_row)]

    for group in feature_groups:
        cols = st.columns(len(group))
        for col, feat in zip(cols, group):
            mn = float(df[feat].min())
            mx = float(df[feat].max())
            med = float(df[feat].median())
            with col:
                input_vals[feat] = st.slider(feat, mn, mx, med, key=feat)

    st.markdown("---")

    if st.button("🔍 Run Prediction", use_container_width=True):
        input_array = np.array([[input_vals[f] for f in feature_cols]])
        input_scaled = scaler.transform(input_array)

        model = rf if model_choice == "Random Forest" else svm
        pred  = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]

        if pred == 1:
            st.markdown(f"""
<div class="result-positive">
    <h2>⚠️ Parkinson's Detected</h2>
    <p style="color:#f0a0a0;font-size:1.1rem;">
        The model predicts <strong>Parkinson's Disease</strong> with <strong>{proba[1]*100:.1f}%</strong> confidence.
    </p>
    <p style="color:#c0706070;font-size:0.85rem;">⚠️ This is a screening tool only. Please consult a medical professional.</p>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="result-negative">
    <h2>✅ No Parkinson's Detected</h2>
    <p style="color:#a0f0c0;font-size:1.1rem;">
        The model predicts <strong>Healthy</strong> with <strong>{proba[0]*100:.1f}%</strong> confidence.
    </p>
    <p style="color:#70a07080;font-size:0.85rem;">ℹ️ Regular check-ups are still recommended.</p>
</div>
""", unsafe_allow_html=True)

        # Probability bar
        st.markdown("#### Prediction Confidence")
        fig, ax = plt.subplots(figsize=(6, 1.2))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        ax.barh(["Healthy", "Parkinson's"], [proba[0], proba[1]],
                color=["#14a085", "#e74c3c"])
        ax.set_xlim(0, 1)
        ax.tick_params(colors="#7aafc0")
        for spine in ax.spines.values():
            spine.set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown("## 📈 Model Performance")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="metric-card"><h2>{rf_acc*100:.1f}%</h2><p>Random Forest Accuracy</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{svm_acc*100:.1f}%</h2><p>SVM Accuracy</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Confusion Matrices")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("#0b1e2d")

    for ax, model, name in zip(axes, [rf, svm], ["Random Forest", "SVM"]):
        ax.set_facecolor("#112233")
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", ax=ax,
                    xticklabels=["Healthy", "Parkinson's"],
                    yticklabels=["Healthy", "Parkinson's"],
                    linewidths=0.5, linecolor="#0b1e2d")
        ax.set_title(name, color="#14a085", fontsize=13)
        ax.set_xlabel("Predicted", color="#7aafc0")
        ax.set_ylabel("Actual",    color="#7aafc0")
        ax.tick_params(colors="#7aafc0")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("### Classification Report")
    tab1, tab2 = st.tabs(["Random Forest", "SVM"])
    with tab1:
        report_rf = classification_report(y_test, rf.predict(X_test),
                                          target_names=["Healthy", "Parkinson's"],
                                          output_dict=True)
        st.dataframe(pd.DataFrame(report_rf).T.style.background_gradient(cmap="YlGnBu"), use_container_width=True)
    with tab2:
        report_svm = classification_report(y_test, svm.predict(X_test),
                                           target_names=["Healthy", "Parkinson's"],
                                           output_dict=True)
        st.dataframe(pd.DataFrame(report_svm).T.style.background_gradient(cmap="YlGnBu"), use_container_width=True)

    st.markdown("### Accuracy Comparison")
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#0b1e2d")
    ax.set_facecolor("#112233")
    ax.bar(["Random Forest", "SVM"], [rf_acc, svm_acc],
           color=["#0d7377", "#14a085"], edgecolor="#1a4a60", width=0.45)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("Accuracy", color="#7aafc0")
    ax.tick_params(colors="#7aafc0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a4a60")
    ax.axhline(0.95, linestyle="--", color="#7aafc0", linewidth=0.8, label="95% line")
    ax.legend(labelcolor="#7aafc0", facecolor="#112233")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
