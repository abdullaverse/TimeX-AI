import streamlit as st
import pandas as pd
import numpy as np
import joblib
import math
import os

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="TimeX AI",
    page_icon="⏱️",
    layout="wide"
)

# ==========================================================
# LOAD CSS
# ==========================================================

if os.path.exists("style.css"):
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==========================================================
# LOAD MODEL
# ==========================================================

try:
    model = joblib.load("timex_model.pkl")
    encoders = joblib.load("label_encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
except Exception as e:
    st.error("Model files not found.")
    st.stop()

# ==========================================================
# HAVERSINE DISTANCE
# ==========================================================

def haversine(lat1, lon1, lat2, lon2):

    R = 6371

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)

    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c

# ==========================================================
# TITLE
# ==========================================================

st.markdown(
"""
# ⏱️ TimeX AI

### Smart Food Delivery Time Prediction System
"""
)

st.write("---")

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Input Details")

age = st.sidebar.slider(
    "Delivery Person Age",
    18,
    60,
    30
)

rating = st.sidebar.slider(
    "Delivery Rating",
    1.0,
    5.0,
    4.5,
    0.1
)

vehicle_condition = st.sidebar.selectbox(
    "Vehicle Condition",
    [0,1,2]
)

multiple = st.sidebar.selectbox(
    "Multiple Deliveries",
    [0,1,2,3]
)

festival = st.sidebar.selectbox(
    "Festival",
    ["No","Yes"]
)

city = st.sidebar.selectbox(
    "City",
    [
        "Urban",
        "Semi-Urban",
        "Metropolitian"
    ]
)

weather = st.sidebar.selectbox(
    "Weather",
    [
        "Sunny",
        "Cloudy",
        "Fog",
        "Stormy",
        "Windy",
        "Sandstorms"
    ]
)

traffic = st.sidebar.selectbox(
    "Traffic Density",
    [
        "Low",
        "Medium",
        "High",
        "Jam"
    ]
)

order_type = st.sidebar.selectbox(
    "Order Type",
    [
        "Snack",
        "Meal",
        "Buffet",
        "Drinks"
    ]
)

vehicle = st.sidebar.selectbox(
    "Vehicle",
    [
        "motorcycle",
        "scooter",
        "electric_scooter",
        "bicycle"
    ]
)

st.sidebar.write("---")

st.sidebar.subheader("Restaurant Location")

res_lat = st.sidebar.number_input(
    "Restaurant Latitude",
    value=13.0827
)

res_lon = st.sidebar.number_input(
    "Restaurant Longitude",
    value=80.2707
)

st.sidebar.subheader("Delivery Location")

del_lat = st.sidebar.number_input(
    "Delivery Latitude",
    value=13.0527
)

del_lon = st.sidebar.number_input(
    "Delivery Longitude",
    value=80.2207
)

st.sidebar.write("---")

order_hour = st.sidebar.slider(
    "Order Hour",
    0,
    23,
    12
)

pickup_hour = st.sidebar.slider(
    "Pickup Hour",
    0,
    23,
    12
)

day = st.sidebar.slider(
    "Day Of Week",
    0,
    6,
    2
)

weekend = st.sidebar.selectbox(
    "Weekend",
    [0,1]
)

# ==========================================================
# DISTANCE
# ==========================================================

distance = haversine(
    res_lat,
    res_lon,
    del_lat,
    del_lon
)

st.metric(
    "Calculated Distance",
    f"{distance:.2f} km"
)

st.write("---")

predict = st.button(
    "🚀 Predict Delivery Time",
    use_container_width=True
)

if predict:

    # ===============================
    # MATCH TRAINING LABELS
    # ===============================

    weather = "conditions " + weather
    traffic = traffic + " "
    order_type = order_type + " "
    vehicle = vehicle + " "
    festival = festival + " "
    city = city + " "

    weather = encoders["Weatherconditions"].transform([weather])[0]
    traffic = encoders["Road_traffic_density"].transform([traffic])[0]
    order_type = encoders["Type_of_order"].transform([order_type])[0]
    vehicle = encoders["Type_of_vehicle"].transform([vehicle])[0]
    festival = encoders["Festival"].transform([festival])[0]
    city = encoders["City"].transform([city])[0]

    data = {
        "Delivery_person_Age": age,
        "Delivery_person_Ratings": rating,
        "Restaurant_latitude": res_lat,
        "Restaurant_longitude": res_lon,
        "Delivery_location_latitude": del_lat,
        "Delivery_location_longitude": del_lon,
        "Weatherconditions": weather,
        "Road_traffic_density": traffic,
        "Vehicle_condition": vehicle_condition,
        "Type_of_order": order_type,
        "Type_of_vehicle": vehicle,
        "multiple_deliveries": multiple,
        "Festival": festival,
        "City": city,
        "Order_Hour": order_hour,
        "Pickup_Hour": pickup_hour,
        "Day_of_Week": day,
        "Weekend": weekend,
        "Distance": distance
    }
    df = pd.DataFrame([data])

    df = df[feature_columns]

    prediction = model.predict(df)[0]

    prediction = round(prediction)
        # ==========================================================
    # RESULT
    # ==========================================================

    st.write("")

    st.success("Prediction Completed Successfully!")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Estimated Time",
            f"{prediction} min"
        )

    with col2:

        if prediction <= 20:
            status = "🟢 Fast"

        elif prediction <= 40:
            status = "🟡 Average"

        else:
            status = "🔴 Slow"

        st.metric(
            "Delivery Status",
            status
        )

    with col3:

        if prediction <= 20:
            eta = "Excellent"

        elif prediction <= 40:
            eta = "Normal"

        else:
            eta = "Delayed"

        st.metric(
            "ETA",
            eta
        )

    st.write("---")

    # ==========================================================
    # INSIGHTS
    # ==========================================================

    c1, c2 = st.columns(2)




    with c1:

        st.subheader("Traffic Analysis")

        traffic_name = encoders["Road_traffic_density"].inverse_transform([traffic])[0].strip()

        if traffic_name == "Jam":
            st.error("Heavy traffic detected. Delivery may be delayed.")

        elif traffic_name == "High":
            st.warning("Traffic is high. Slight delay expected.")

        elif traffic_name == "Medium":
            st.info("Moderate traffic.")

        else:
            st.success("Traffic is low.")

        st.write("")

        st.subheader("Weather Analysis")

        weather_name = encoders["Weatherconditions"].inverse_transform([weather])[0]
        weather_name = weather_name.replace("conditions ", "")

        if weather_name == "Stormy":
            st.error("Stormy weather may increase delivery time.")

        elif weather_name == "Fog":
            st.warning("Fog may reduce rider visibility.")

        elif weather_name == "Sandstorms":
            st.warning("Sandstorm conditions may slow delivery.")

        elif weather_name == "Cloudy":
            st.info("Cloudy weather.")

        elif weather_name == "Windy":
            st.info("Windy conditions.")

        else:
            st.success("Sunny weather.")

    with c2:

        st.subheader("Distance Analysis")

        if distance < 3:
            st.success(
                f"Distance is only {distance:.2f} km."
            )

        elif distance < 8:
            st.info(
                f"Distance is {distance:.2f} km."
            )

        elif distance < 15:
            st.warning(
                f"Distance is {distance:.2f} km."
            )

        else:
            st.error(
                f"Long distance ({distance:.2f} km)."
            )

        st.write("")

        st.subheader("Prediction Summary")

        st.write(f"Estimated Delivery Time : **{prediction} Minutes**")

        st.write(f"Delivery Status : **{status}**")

        st.write(f"Distance : **{distance:.2f} km**")

        st.write(f"Traffic : **{traffic_name}**")

        st.write(f"Weather : **{weather_name}**")

    st.write("---")

    st.subheader("Input Summary")

    summary = pd.DataFrame({
        "Feature":[
            "Age",
            "Rating",
            "Vehicle Condition",
            "Multiple Deliveries",
            "Distance (km)",
            "Order Hour",
            "Pickup Hour",
            "Weekend"
        ],
        "Value":[
            age,
            rating,
            vehicle_condition,
            multiple,
            round(distance,2),
            order_hour,
            pickup_hour,
            weekend
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True
    )

# ==========================================================
# FOOTER
# ==========================================================

st.write("---")

st.markdown(
"""
<div style='text-align:center;'>

### ⏱️ TimeX AI

Smart Food Delivery Time Prediction System

Developed using

**Python | Streamlit | XGBoost | Machine Learning**

</div>
""",
unsafe_allow_html=True
)