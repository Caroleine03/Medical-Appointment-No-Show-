import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page Config ──
st.set_page_config(
    page_title="Medical Appointment System",
    page_icon="🏥",
    layout="wide"
)

# ── Load Models ──
@st.cache_resource
def load_models():
    noshow_model    = joblib.load('xgboost_noshow_model.pkl')
    demand_model    = joblib.load('xgboost_demand_model.pkl')
    scaler          = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    place_risk      = joblib.load('place_risk_scores.pkl')
    return noshow_model, demand_model, scaler, feature_columns, place_risk

noshow_model, demand_model, scaler, feature_columns, place_risk = load_models()

# ── Title ──
st.title("🏥 Medical Appointment Analytics System")
st.markdown("**CER Rehabilitation Center — No-Show Prediction & Demand Forecasting**")
st.divider()

# ── Tabs ──
tab1, tab2, tab3 = st.tabs([
    "🔴 No-Show Risk Predictor",
    "📈 Demand Forecaster",
    "📊 EDA Dashboard"
])

# ════════════════════════════════════════
# TAB 1: NO-SHOW RISK PREDICTOR
# ════════════════════════════════════════
with tab1:
    st.header("🔴 No-Show Risk Predictor")
    st.markdown("Enter patient details to predict no-show risk")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Patient Info")
        gender = st.selectbox("Gender", ["Male", "Female", "Unknown"])
        age = st.slider("Age", 0, 100, 30)
        under_12 = 1 if age < 12 else 0
        over_60  = 1 if age > 60 else 0

    with col2:
        st.subheader("Health Conditions")
        hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        diabetes     = st.selectbox("Diabetes",     ["No", "Yes"])
        alcoholism   = st.selectbox("Alcoholism",   ["No", "Yes"])
        handicap     = st.selectbox("Handicap",     ["No", "Yes"])
        scholarship  = st.selectbox("Scholarship",  ["No", "Yes"])

    with col3:
        st.subheader("Appointment Info")
        speciality = st.selectbox("Speciality", [
            "psychotherapy", "speech therapy", "physiotherapy",
            "occupational therapy", "pedagogo", "enf", "assist",
            "sem especialidade", "Unknown"])
        shift    = st.selectbox("Shift", ["Morning", "Afternoon"])
        sms      = st.selectbox("SMS Received", ["No", "Yes"])
        disability = st.selectbox("Disability", [
            "intellectual", "motor", "unknown"])
        needs_companion = st.selectbox("Needs Companion", ["No", "Yes"])

    # Weather Info
    st.subheader("Weather & Location")
    col4, col5, col6 = st.columns(3)
    with col4:
        avg_temp  = st.slider("Avg Temperature (°C)", 15.0, 30.0, 20.0)
        max_temp  = st.slider("Max Temperature (°C)", 15.0, 35.0, 25.0)
        heat_intensity = st.selectbox("Heat Intensity", [
            "heavy_cold", "cold", "mild", "warm", "heavy_warm"])
    with col5:
        avg_rain  = st.slider("Avg Rainfall (mm)", 0.0, 3.0, 0.1)
        max_rain  = st.slider("Max Rainfall (mm)", 0.0, 3.0, 0.1)
        rain_intensity = st.selectbox("Rain Intensity", [
            "no_rain", "weak", "moderate", "heavy"])
    with col6:
        rainy_before = st.selectbox("Rainy Day Before",  ["No", "Yes"])
        storm_before = st.selectbox("Storm Day Before",  ["No", "Yes"])
        place_input  = st.selectbox("City Risk Level", [
            "Low (like Itajaí)",
            "Medium (like Navegantes)",
            "High (like Unknown)"])
        appointment_time = st.slider("Appointment Time", 0, 23, 9)
        month      = st.slider("Month", 1, 12, 6)
        day_of_week= st.slider("Day of Week (0=Mon)", 0, 6, 2)
        week       = st.slider("Week of Year", 1, 52, 25)

    # Predict Button
    if st.button("🔍 Predict No-Show Risk", type="primary"):
        with st.spinner("Predicting..."):

            # Encode inputs
            gender_enc    = 1 if gender=="Male" else (0 if gender=="Female" else -1)
            shift_enc     = 0 if shift=="Morning" else 1
            sms_enc       = 1 if sms=="Yes" else 0
            rain_enc      = {"no_rain":0,"weak":1,"moderate":2,"heavy":3}[rain_intensity]
            heat_enc      = {"heavy_cold":0,"cold":1,"mild":2,"warm":3,"heavy_warm":4}[heat_intensity]
            hyper_enc     = 1 if hypertension=="Yes" else 0
            diab_enc      = 1 if diabetes=="Yes" else 0
            alc_enc       = 1 if alcoholism=="Yes" else 0
            hand_enc      = 1 if handicap=="Yes" else 0
            schol_enc     = 1 if scholarship=="Yes" else 0
            comp_enc      = 1 if needs_companion=="Yes" else 0
            rainy_enc     = 1 if rainy_before=="Yes" else 0
            storm_enc     = 1 if storm_before=="Yes" else 0
            place_enc     = {"Low (like Itajaí)":0.09,
                            "Medium (like Navegantes)":0.11,
                            "High (like Unknown)":0.35}[place_input]

            # Speciality encoding
            spec_cols = {
                'spec_Unknown':0, 'spec_assist':0, 'spec_enf':0,
                'spec_occupational therapy':0, 'spec_pedagogo':0,
                'spec_physiotherapy':0, 'spec_psychotherapy':0,
                'spec_sem especialidade':0, 'spec_speech therapy':0
            }
            spec_key = f"spec_{speciality}"
            if spec_key in spec_cols:
                spec_cols[spec_key] = 1

            # Disability encoding
            disab_cols = {
                'disab_intellectual':0,
                'disab_motor':0,
                'disab_unknown':0
            }
            disab_key = f"disab_{disability}"
            if disab_key in disab_cols:
                disab_cols[disab_key] = 1

            # Build input row
            input_data = {
                'appointment_time'      : appointment_time,
                'gender'                : gender_enc,
                'appointment_shift'     : shift_enc,
                'age'                   : age,
                'under_12_years_old'    : under_12,
                'over_60_years_old'     : over_60,
                'patient_needs_companion': comp_enc,
                'average_temp_day'      : avg_temp,
                'average_rain_day'      : avg_rain,
                'max_temp_day'          : max_temp,
                'max_rain_day'          : max_rain,
                'rainy_day_before'      : rainy_enc,
                'storm_day_before'      : storm_enc,
                'rain_intensity'        : rain_enc,
                'heat_intensity'        : heat_enc,
                'hypertension'          : hyper_enc,
                'diabetes'              : diab_enc,
                'alcoholism'            : alc_enc,
                'handicap'              : hand_enc,
                'scholarship'           : schol_enc,
                'sms_received'          : sms_enc,
                'month'                 : month,
                'day_of_week'           : day_of_week,
                'week'                  : week,
                'place_risk_score'      : place_enc,
                **spec_cols,
                **disab_cols
            }

            input_df = pd.DataFrame([input_data])
            input_df = input_df[feature_columns]
            input_scaled = scaler.transform(input_df)

            # Predict
            prob = noshow_model.predict_proba(input_scaled)[0][1]
            pred = noshow_model.predict(input_scaled)[0]

            # Display result
            st.divider()
            col_r1, col_r2, col_r3 = st.columns(3)

            with col_r1:
                st.metric("No-Show Probability", f"{prob*100:.1f}%")

            with col_r2:
                if prob < 0.3:
                    st.success("✅ LOW RISK — Likely to attend")
                elif prob < 0.6:
                    st.warning("⚠️ MEDIUM RISK — May not attend")
                else:
                    st.error("🚨 HIGH RISK — Likely to miss!")

            with col_r3:
                if prob >= 0.5:
                    st.info("💡 Recommendation: Send SMS reminder!")
                else:
                    st.info("💡 Recommendation: No action needed")

            # Risk gauge
            st.progress(float(prob))
            st.caption(f"Risk Score: {prob*100:.1f}% (0% = certain to show, 100% = certain to miss)")

# ════════════════════════════════════════
# TAB 2: DEMAND FORECASTER
# ════════════════════════════════════════
with tab2:
    st.header("📈 Weekly Demand Forecaster")
    st.markdown("Predict appointment volume for a specific week")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Week Details")
        f_month    = st.slider("Month",          1, 12, 3,  key="f_month")
        f_week_num = st.slider("Week of Year",   1, 52, 12, key="f_week")
        f_quarter  = st.slider("Quarter",        1, 4,  1,  key="f_quarter")
        f_year     = st.selectbox("Year", [2024, 2025, 2026])

    with col2:
        st.subheader("Recent Demand History")
        f_lag1 = st.number_input("Last week appointments",     value=1800)
        f_lag2 = st.number_input("2 weeks ago appointments",   value=1700)
        f_lag3 = st.number_input("3 weeks ago appointments",   value=1900)
        f_lag4 = st.number_input("4 weeks ago appointments",   value=1600)

    # Auto calculate rolling features
    f_rolling2 = (f_lag1 + f_lag2) / 2
    f_rolling4 = (f_lag1 + f_lag2 + f_lag3 + f_lag4) / 4
    f_rolling4_std = np.std([f_lag1, f_lag2, f_lag3, f_lag4])

    st.info(f"📊 2-week avg: {f_rolling2:.0f} | 4-week avg: {f_rolling4:.0f} | 4-week std: {f_rolling4_std:.0f}")

    if st.button("📈 Forecast Demand", type="primary"):
        with st.spinner("Forecasting..."):

            input_demand = pd.DataFrame([{
                'week_num'      : f_week_num,
                'month'         : f_month,
                'quarter'       : f_quarter,
                'year'          : f_year,
                'lag_1'         : f_lag1,
                'lag_2'         : f_lag2,
                'lag_3'         : f_lag3,
                'lag_4'         : f_lag4,
                'rolling_2_mean': f_rolling2,
                'rolling_4_mean': f_rolling4,
                'rolling_4_std' : f_rolling4_std
            }])

            prediction = demand_model.predict(input_demand)[0]

            st.divider()
            col_d1, col_d2, col_d3 = st.columns(3)

            with col_d1:
                st.metric("Predicted Appointments", f"{int(prediction):,}")
            with col_d2:
                daily_avg = int(prediction / 5)
                st.metric("Estimated Daily Average", f"{daily_avg:,}")
            with col_d3:
                if prediction < 1000:
                    st.info("🟢 Quiet Week — Minimal staff needed")
                elif prediction < 2500:
                    st.warning("🟡 Normal Week — Standard staffing")
                else:
                    st.error("🔴 Busy Week — Extra staff needed!")

            # Staffing recommendation
            st.divider()
            st.subheader("👥 Staffing Recommendation")
            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            col_s1.metric("Physiotherapists", f"{max(1, int(prediction/500))}")
            col_s2.metric("Psychotherapists", f"{max(1, int(prediction/600))}")
            col_s3.metric("Speech Therapists",f"{max(1, int(prediction/550))}")
            col_s4.metric("Occupational",     f"{max(1, int(prediction/700))}")

# ════════════════════════════════════════
# TAB 3: EDA DASHBOARD
# ════════════════════════════════════════
with tab3:
    st.header("📊 EDA Dashboard")

    # Load data
    @st.cache_data
    def load_data():
        df = pd.read_csv('Medical_appointment_data.csv')
        return df

    df_app = load_data()

    # Key metrics
    st.subheader("📌 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Appointments", f"{len(df_app):,}")
    col2.metric("No-Show Rate", "31.8%")
    col3.metric("Total Cities", "13")
    col4.metric("Date Range", "Jan 2020 - May 2021")

    st.divider()

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("No-Show Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        df_app['no_show'].value_counts().plot(
            kind='bar', color=['steelblue','tomato'], ax=ax)
        ax.set_title('No-Show Distribution')
        ax.set_xlabel('No Show')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=0)
        st.pyplot(fig)

    with col2:
        st.subheader("No-Show Rate by Speciality")
        fig, ax = plt.subplots(figsize=(6, 4))
        noshow_by_spec = df_app.groupby('specialty')['no_show'].apply(
            lambda x: (x=='yes').mean() * 100).sort_values(ascending=False)
        noshow_by_spec.plot(kind='bar', color='tomato', ax=ax)
        ax.set_title('No-Show Rate by Speciality (%)')
        ax.set_xlabel('Speciality')
        ax.set_ylabel('No-Show Rate (%)')
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        df_app['age'].dropna().plot(kind='hist', bins=30,
                                    color='steelblue', ax=ax)
        ax.set_title('Age Distribution')
        ax.set_xlabel('Age')
        ax.set_ylabel('Count')
        st.pyplot(fig)

    with col4:
        st.subheader("Top 10 Cities by Appointments")
        fig, ax = plt.subplots(figsize=(6, 4))
        df_app['place'].value_counts().head(10).plot(
            kind='bar', color='steelblue', ax=ax)
        ax.set_title('Top 10 Cities')
        ax.set_xlabel('City')
        ax.set_ylabel('Appointments')
        ax.tick_params(axis='x', rotation=45)
        st.pyplot(fig)

    # Model Performance
    st.divider()
    st.subheader("🤖 Model Performance Summary")
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown("**No-Show Classification (XGBoost)**")
        perf_data = {
            'Metric': ['F1 Score', 'ROC-AUC', 'Precision', 'Recall'],
            'Score' : [0.7336, 0.8870, 0.6806, 0.7956]
        }
        st.dataframe(pd.DataFrame(perf_data), hide_index=True)

    with col_m2:
        st.markdown("**Demand Forecasting (XGBoost)**")
        demand_data = {
            'Metric': ['MAPE', 'R²', 'MAE', 'RMSE'],
            'Score' : ['17.74%', '0.69', '362', '602']
        }
        st.dataframe(pd.DataFrame(demand_data), hide_index=True)