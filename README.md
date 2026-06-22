\# 🏥 Medical Appointment No-Show Prediction \& Demand Forecasting



\## 📌 Project Overview

This project develops two machine learning systems for the 

University of Vale do Itajaí Center of Specialization in 

Physical and Intellectual Rehabilitation (CER) — an outpatient 

rehabilitation facility in southern Brazil.



The clinic faces a 31.8% no-show rate (higher than the typical 

10-20%), causing significant revenue loss and inefficient 

staff scheduling.



\---



\## 🎯 Business Objectives

\- Predict whether a patient will miss their appointment

\- Forecast weekly appointment demand for staff planning

\- Provide actionable insights for clinic management



\---



\## 📊 Dataset

\- \*\*Size:\*\* 109,593 rows × 26 columns

\- \*\*Period:\*\* January 2020 — May 2021

\- \*\*Target:\*\* no\_show (yes/no)

\- \*\*Source:\*\* CER Rehabilitation Center, Santa Catarina, Brazil





\*\*Features include:\*\*

\- Patient: gender, age, disability, needs\_companion

\- Appointment: specialty, shift, date, time

\- Health: hypertension, diabetes, alcoholism, handicap

\- Weather: temperature, rainfall, heat/rain intensity

\- Location: city (place)



\---



\## 🤖 Models Built



\### 1. No-Show Classification (Binary)

| Model | F1 Score | ROC-AUC | Recall |

|-------|----------|---------|--------|

| Logistic Regression | 0.7176 | 0.8825 | 0.7614 |

| Random Forest | 0.6956 | 0.8797 | 0.6328 |

| \*\*XGBoost\*\* ✅ | \*\*0.7336\*\* | \*\*0.8870\*\* | \*\*0.7956\*\* |



\*\*Best Model: XGBoost\*\*

\- F1 Score: 0.7336 ✅ (target > 0.70)

\- ROC-AUC: 0.8870 ✅ (target > 0.75)



\### 2. Demand Forecasting (Weekly)

| Model | MAPE | R² |

|-------|------|-----|

| Linear Regression | FAKE (leakage) | 1.0 |

| Random Forest | 20.56% | 0.67 |

| \*\*XGBoost\*\* ✅ | \*\*17.74%\*\* | \*\*0.69\*\* |



\*\*Best Model: XGBoost Regressor\*\*

\- MAPE: 17.74% ✅ (target < 20%)

\- R²: 0.6894 ✅ (target > 0.65)



\---



\## 🔍 Key Findings



\### Top Factors Predicting No-Show:

1\. \*\*Place Risk Score\*\* — city location is #1 predictor

2\. \*\*Unknown Disability\*\* — missing info = higher risk

3\. \*\*Over 60 Years Old\*\* — elderly patient behavior

4\. \*\*Storm Day Before\*\* — weather impact is delayed

5\. \*\*Heat Intensity\*\* — extreme cold increases no-show



\### Business Insights:

\- Patients from unknown locations have 35% no-show rate

\- sem especialidade (no specialty) has 53% no-show rate

\- heavy\_cold days have 53% no-show rate

\- Patients WITH chronic conditions show up MORE

\- Normal weekly demand = \~1,737 appointments

\- Peak weekly demand = 4,914 appointments



\---



\## 🖥️ Streamlit Application



\### Features:

\- \*\*Tab 1:\*\* No-Show Risk Predictor

&#x20; - Input patient details

&#x20; - Returns risk probability (0-100%)

&#x20; - Low/Medium/High risk classification

&#x20; - SMS reminder recommendation



\- \*\*Tab 2:\*\* Demand Forecaster

&#x20; - Input week details and recent history

&#x20; - Predicts weekly appointment volume

&#x20; - Staffing recommendations by specialty



\- \*\*Tab 3:\*\* EDA Dashboard

&#x20; - Key metrics and visualizations

&#x20; - No-show patterns by speciality and city

&#x20; - Model performance summary



\### How to Run:

```bash

\# Install dependencies

pip install streamlit xgboost scikit-learn pandas numpy matplotlib seaborn joblib



\# Run the app

python -m streamlit run app.py

```



App opens at: http://localhost:8501



\---



\## 📁 Project Structure



medical-appointment-noshow/



├── notebook.ipynb                 # EDA, preprocessing, modeling



├── app.py                         # Streamlit application



├── xgboost\_noshow\_model.pkl       # No-show classifier



├── xgboost\_demand\_model.pkl       # Demand forecasting model



├── scaler.pkl                     # Feature scaler



├── feature\_columns.pkl            # Feature column names



├── place\_risk\_scores.pkl          # City risk scores



└── README.md                      # Project documentation



\---



\## 🛠️ Tech Stack

\- \*\*Language:\*\* Python 3.x

\- \*\*Data:\*\* Pandas, NumPy

\- \*\*Visualization:\*\* Matplotlib, Seaborn

\- \*\*ML Models:\*\* Scikit-learn, XGBoost

\- \*\*Imbalance:\*\* Class weights (scale\_pos\_weight)

\- \*\*App:\*\* Streamlit

\- \*\*Model Saving:\*\* Joblib



\---



\## 📈 Project Workflow

Data Loading \& Exploration



Null Value Handling



→ Age: smart fill using under\_12/over\_60 flags



→ Weather: date-wise mean imputation



→ Others: mode/ffill



Exploratory Data Analysis



→ Univariate \& Bivariate analysis



→ Weather, health, time pattern analysis

Feature Engineering



→ Label/Ordinal/One-Hot/Target encoding



→ Temporal feature extraction



Classification Model



→ 3 models compared



→ XGBoost selected as best



Demand Forecasting



→ Weekly aggregation



→ Lag \& rolling features



→ XGBoost regressor selected



Streamlit Deployment



\---



\## 📝 Notes

\- COVID-19 significantly impacted 2020 data

\- Weekly aggregation used for forecasting 

&#x20; (daily data too noisy due to COVID)

\- Class imbalance handled via scale\_pos\_weight

\- Chronological split used for time series

