import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Breast Cancer ML Dashboard", layout="wide")

# ==============================
# LOAD MODEL + SCALER
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "../models/model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "../models/scaler.pkl"))

# ==============================
# LOAD DATASET (FOR EDA)
# ==============================
df = pd.read_csv(os.path.join(BASE_DIR, "../data/raw/data.csv"))

# Clean dataset (same as notebook)
df.drop(columns=['id', 'Unnamed: 32'], errors='ignore', inplace=True)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# ==============================
# FEATURES
# ==============================
FEATURES = [
    'radius_mean','texture_mean','perimeter_mean','area_mean',
    'smoothness_mean','compactness_mean','concavity_mean',
    'symmetry_mean','fractal_dimension_mean'
]

# ==============================
# TITLE
# ==============================
st.title("🔬 Breast Cancer Prediction & Analytics Dashboard")

st.markdown("""
This dashboard combines:
- 🧠 Machine Learning Prediction  
- 📊 Data Insights (EDA)  
- 📈 Model Performance Analysis  
""")

# ==============================
# TABS
# ==============================
tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Data Insights", "📈 Model Performance"])

# =========================================================
# 🔍 TAB 1: PREDICTION
# =========================================================
with tab1:

    st.subheader("Enter Feature Values")

    # Grid Layout
    col1, col2, col3 = st.columns(3)

    with col1:
        radius_mean = st.number_input("radius_mean", value=14.0)

    with col2:
        texture_mean = st.number_input("texture_mean", value=20.0)

    with col3:
        perimeter_mean = st.number_input("perimeter_mean", value=90.0)

    col4, col5, col6 = st.columns(3)

    with col4:
        area_mean = st.number_input("area_mean", value=600.0)

    with col5:
        smoothness_mean = st.number_input("smoothness_mean", value=0.1)

    with col6:
        compactness_mean = st.number_input("compactness_mean", value=0.1)

    col7, col8, col9 = st.columns(3)

    with col7:
        concavity_mean = st.number_input("concavity_mean", value=0.05)

    with col8:
        symmetry_mean = st.number_input("symmetry_mean", value=0.2)

    with col9:
        fractal_dimension_mean = st.number_input("fractal_dimension_mean", value=0.07)

    inputs = [
        radius_mean, texture_mean, perimeter_mean,
        area_mean, smoothness_mean, compactness_mean,
        concavity_mean, symmetry_mean, fractal_dimension_mean
    ]

    if st.button("Predict"):

        input_df = pd.DataFrame([inputs], columns=FEATURES)
        scaled = scaler.transform(input_df)

        prediction = model.predict(scaled)[0]
        probs = model.predict_proba(scaled)[0]

        st.subheader("Prediction Result")

        colA, colB = st.columns(2)

        with colA:
            if prediction == 1:
                st.error("⚠️ Malignant")
            else:
                st.success("✅ Benign")

        with colB:
            st.metric("Malignant Probability", f"{probs[1]:.4f}")
            st.metric("Benign Probability", f"{probs[0]:.4f}")


# =========================================================
# 📊 TAB 2: DATA INSIGHTS
# =========================================================
with tab2:

    st.subheader("📊 Feature Distributions")

    fig, ax = plt.subplots(3, 3, figsize=(12,8))
    for i, feature in enumerate(FEATURES):
        row = i // 3
        col = i % 3
        ax[row, col].hist(df[feature], bins=20)
        ax[row, col].set_title(feature)

    st.pyplot(fig)

    st.subheader("🔗 Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(8,5))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap='coolwarm', ax=ax2)
    st.pyplot(fig2)

    st.subheader("📦 Feature vs Diagnosis")

    selected_feature = st.selectbox("Select Feature", FEATURES)

    fig3, ax3 = plt.subplots()
    sns.boxplot(x='diagnosis', y=selected_feature, data=df, ax=ax3)
    st.pyplot(fig3)

# =========================================================
# 📈 TAB 3: MODEL PERFORMANCE
# =========================================================
with tab3:

    st.subheader("📈 Model Comparison")

    results = pd.DataFrame({
        "Model": ["Baseline", "SMOTE"],
        "Accuracy": [0.9247, 0.9139],
        "Precision": [0.8181, 0.7826],
        "Recall": [0.8571, 0.8571]
    })

    st.dataframe(results)

    st.subheader("📊 Metrics Comparison Chart")

    fig4, ax4 = plt.subplots()

    x = np.arange(len(results["Model"]))

    ax4.bar(x - 0.2, results["Accuracy"], 0.2, label="Accuracy")
    ax4.bar(x, results["Precision"], 0.2, label="Precision")
    ax4.bar(x + 0.2, results["Recall"], 0.2, label="Recall")

    ax4.set_xticks(x)
    ax4.set_xticklabels(results["Model"])
    ax4.legend()

    st.pyplot(fig4)

    st.subheader("🧠 Insights")

    st.markdown("""
- SMOTE slightly reduced **precision** due to increased false positives  
- **Recall remained stable**, meaning detection ability was already strong  
- Demonstrates that SMOTE is **not always necessary**  
- Highlights importance of **data-driven decisions in ML**
""")