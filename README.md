# 🔬 Breast Cancer Prediction & Analytics Dashboard

An end-to-end Machine Learning project that predicts whether a tumor is **Benign or Malignant** and provides **interactive analytics, data insights, and model comparison**.

---

## 🚀 Project Overview

This project demonstrates a complete ML pipeline:

- 📊 Data Cleaning & Preprocessing  
- 📈 Exploratory Data Analysis (EDA)  
- ⚖️ Handling Class Imbalance using SMOTE  
- 🤖 Model Training (Logistic Regression)  
- 📊 Model Evaluation (Before vs After SMOTE)  
- 🌐 Interactive Dashboard using Streamlit  

---

## 🎯 Key Features

- 🔍 Real-time prediction using user inputs  
- 📊 Visual analytics (feature distributions, heatmaps)  
- 📈 Model performance comparison (Baseline vs SMOTE)  
- 🧠 Explainable insights into model behavior  
- 💻 Clean and interactive UI  

---

## 🧠 Machine Learning Pipeline

1. Data Cleaning  
2. Feature Selection (Top 9 meaningful features)  
3. Train-Test Split  
4. Feature Scaling (StandardScaler)  
5. Baseline Model Training  
6. Model Evaluation  
7. SMOTE (Synthetic Minority Oversampling Technique)  
8. Retraining Model  
9. Performance Comparison  
10. Model Saving  

---

## 📊 Model Performance

| Model     | Accuracy | Precision | Recall |
|----------|----------|----------|--------|
| Baseline | 0.9247   | 0.8181   | 0.8571 |
| SMOTE    | 0.9139   | 0.7826   | 0.8571 |

### 🔍 Key Insight:
- SMOTE did **not significantly improve recall**
- Precision decreased due to **increase in false positives**
- Shows that SMOTE should be used **conditionally, not blindly**

---

## 🧾 Features Used

- radius_mean  
- texture_mean  
- perimeter_mean  
- area_mean  
- smoothness_mean  
- compactness_mean  
- concavity_mean  
- symmetry_mean  
- fractal_dimension_mean  

---

## 🖥️ Dashboard Preview

### 🔍 Prediction
- Input tumor features  
- Get prediction + probabilities  

### 📊 Data Insights
- Feature distributions  
- Correlation heatmap  
- Feature vs target analysis  

### 📈 Model Performance
- Baseline vs SMOTE comparison  
- Visual performance charts  

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/breast-cancer-ml-dashboard.git
cd breast-cancer-ml-dashboard
2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # Windows
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Run the App
cd app
streamlit run app.py
📁 Project Structure
Adaptive-Synthetic-Augmentation/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── data.csv
│
├── models/
│   ├── model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── project.ipynb
│
├── requirements.txt
└── README.md
📦 Technologies Used
Python
Scikit-learn
Pandas
NumPy
Matplotlib & Seaborn
Streamlit
Imbalanced-learn (SMOTE)