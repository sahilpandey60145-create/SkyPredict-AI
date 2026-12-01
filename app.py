import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import datetime

with open("flight_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("flight_columns.pkl", "rb") as f:
    columns = pickle.load(f)

st.set_page_config(
    page_title="SkyPredict AI",
    page_icon="✈️",
    layout="wide"
)
if "history" not in st.session_state:
    st.session_state.history = []
    

# Custom design
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
h1, h2, h3 {
    color: #60a5fa;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 50px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("✈️ SkyPredict AI")
st.markdown("### Machine Learning Flight Delay Prediction")
st.write("Predict flight delay probability using machine learning.")

st.divider()

# Sidebar
st.sidebar.title("✈️ SkyPredict AI")
st.sidebar.info("Flight Prediction System")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Mode: Demo Prediction")
# About Project
with st.expander("ℹ️ About SkyPredict AI"):

    st.write("""
    SkyPredict AI is a Machine Learning project
    designed to predict the possibility of flight delays.

    **Algorithm:** Random Forest Classifier

    **Inputs:**
    - Airline
    - Departure Hour
    - Weather
    - Airport Traffic
    - Flight Distance

    **Output:**
    - Delay Probability
    - Predicted Flight Status

    **Dataset:** Simulated educational dataset.

    **Purpose:** Learning and demonstration of Machine Learning.
    """)
  
# Input
# Input
st.subheader("Flight Details")

airport_list = [
    "Delhi (DEL)",
    "Mumbai (BOM)",
    "Bengaluru (BLR)",
    "Hyderabad (HYD)",
    "Chennai (MAA)",
    "Kolkata (CCU)",
    "Gwalior (GWL)",
    "Raipur (RPR)"
]

from_airport = st.selectbox("From Airport", airport_list)
to_airport = st.selectbox(
    "To Airport",
    [a for a in airport_list if a != from_airport]
)

col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox(
        "Airline",
        ["IndiGo", "Air India", "SpiceJet", "Vistara"]
    )

    departure_hour = st.slider(
        "Departure Hour", 0, 23, 12
    )

    weather = st.selectbox(
        "Weather", ["Clear", "Rain", "Fog"]
    )

with col2:
    traffic = st.selectbox(
        "Airport Traffic", ["Low", "Medium", "High"]
    )

    distance = st.number_input(
        "Flight Distance (KM)",
        min_value=100,
        max_value=5000,
        value=1000
    )

st.divider()

if st.button("🔍 Predict Flight Delay"):

    new_flight = pd.DataFrame([{
        "Airline": airline,
        "Departure_Hour": departure_hour,
        "Weather": weather,
        "Traffic": traffic,
        "Distance": distance
    }])

    encoded = pd.get_dummies(new_flight)
    encoded = encoded.reindex(columns=columns, fill_value=0)

    prediction = model.predict(encoded)[0]
    probabilities = model.predict_proba(encoded)[0]

    delay_probability = probabilities[1] * 100

    st.subheader("Prediction Dashboard")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Delay Probability",
            f"{delay_probability:.2f}%"
        )

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=delay_probability,
            title={"text": "Delay Probability"},
            gauge={"axis": {"range": [0, 100]}}
        ))

        st.plotly_chart(fig_gauge, use_container_width=True)

    with c2:
        result = "Delay Likely" if prediction == 1 else "On-Time Likely"
        st.metric("Predicted Status", result)
        st.session_state.history.append({
            "Prediction Date & Time": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
        "From Airport": from_airport,
        "To Airport": to_airport,
        "Airline": airline,
        "Weather": weather,
        "Traffic": traffic,
        "Distance": distance,
        "Delay Probability": round(delay_probability, 2),
        "Status": result
    })

    st.progress(int(delay_probability))

    if prediction == 1:
        st.warning("⚠️ Delay Likely")
    else:
        st.success("✅ On-Time Likely")
        st.subheader("📌 Flight Risk Level")

    if delay_probability < 30:
        st.info("🟢 Low Risk")
    elif delay_probability < 70:
        st.warning("🟡 Moderate Risk")
    else:
        st.error("🔴 High Risk")

    st.subheader("Flight Information")

    st.write("Airline:", airline)
    st.write("Departure Hour:", departure_hour)
    st.write("Weather:", weather)
    st.write("Traffic:", traffic)
    st.write("Distance:", distance, "KM")

    st.caption(
        "Educational demonstration using simulated data. "
        "Predictions are not real-world flight forecasts."
    )

st.divider()

st.caption("SkyPredict AI | Machine Learning Project")

st.subheader("📊 Prediction History")

st.divider()

st.subheader("📊 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    if st.button("🗑️ Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

    st.dataframe(history_df, use_container_width=True)

    csv_data = history_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Prediction Report",
        data=csv_data,
        file_name="SkyPredict_Flight_Report.csv",
        mime="text/csv"
    )

    delay_count = sum(history_df["Status"] == "Delay Likely")
    ontime_count = sum(history_df["Status"] == "On-Time Likely")

    st.subheader("✈️ Delay vs On-Time Chart")

    fig, ax = plt.subplots()

    ax.pie(
        [delay_count, ontime_count],
        labels=["Delay Likely", "On-Time Likely"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Flight Prediction Distribution")
    st.pyplot(fig)
    plt.close(fig)

    total_predictions = len(history_df)
    average_probability = history_df["Delay Probability"].mean()

    st.subheader("Dashboard Statistics")

    m1, m2, m3 = st.columns(3)

    m1.metric("Total Predictions", total_predictions)
    m2.metric("Delay Predictions", delay_count)
    m3.metric("Average Delay Probability", f"{average_probability:.2f}%")

    st.subheader("Delay Probability Chart")
    st.bar_chart(history_df["Delay Probability"])

else:
    st.info("Make a prediction to view dashboard statistics.")