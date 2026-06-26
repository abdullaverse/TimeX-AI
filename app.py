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
# CITY COORDINATES
# ==========================================================

locations = {
    "Chennai": {
        "Anna Nagar": (13.0878, 80.2101),
        "T. Nagar": (13.0418, 80.2341),
        "Adyar": (13.0067, 80.2574),
        "Velachery": (12.9815, 80.2180),
        "Tambaram": (12.9249, 80.1000),
        "Porur": (13.0352, 80.1586)
    },

    "Bangalore": {
        "Whitefield": (12.9698, 77.7499),
        "Indiranagar": (12.9784, 77.6408),
        "Koramangala": (12.9352, 77.6245),
        "Electronic City": (12.8399, 77.6770)
    },

    "Hyderabad": {
        "Gachibowli": (17.4401, 78.3489),
        "Madhapur": (17.4483, 78.3915),
        "Banjara Hills": (17.4126, 78.4482)
    },

    "Mumbai": {
        "Andheri": (19.1136, 72.8697),
        "Bandra": (19.0596, 72.8295),
        "Powai": (19.1197, 72.9050)
    }
}
# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("📝 Input Details")

# ==========================================================
# DELIVERY PARTNER DETAILS
# ==========================================================

st.sidebar.subheader("🚴 Delivery Partner")

age = st.sidebar.slider(
    "Delivery Person Age",
    min_value=18,
    max_value=60,
    value=30,
    help="Age of the delivery partner."
)

rating = st.sidebar.slider(
    "Delivery Rating",
    min_value=1.0,
    max_value=5.0,
    value=4.5,
    step=0.1,
    help="""
Customer rating of the delivery partner.

⭐ 5.0 = Excellent
⭐ 4.5 = Very Good
⭐ 4.0 = Good
⭐ 3.5 = Average
"""
)

vehicle_condition = st.sidebar.selectbox(
    "Vehicle Condition",
    [0, 1, 2],
    format_func=lambda x: {
        0: "Poor",
        1: "Fair",
        2: "Good"
    }[x],
    help="""
Vehicle Condition

0 = Poor
1 = Fair
2 = Good
"""
)

multiple = st.sidebar.selectbox(
    "Multiple Deliveries",
    [0, 1, 2],
    format_func=lambda x: {
        0: "Only this order",
        1: "Two orders",
        2: "Three or More Orders"
    }[x],
    help="""
Number of orders assigned to the rider.
"""
)

festival = st.sidebar.selectbox(
    "Festival",
    ["No", "Yes"],
    help="""
Select 'Yes' if today is a festival or public holiday.
"""
)

city = st.sidebar.selectbox(
    "City",
    [
        "Urban",
        "Semi-Urban",
        "Metropolitian"
    ],
    help="""
Urban = City

Semi-Urban = Town

Metropolitian = Metro City
"""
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
    ],
    help="""
Current weather condition.
"""
)

traffic = st.sidebar.selectbox(
    "Traffic Density",
    [
        "Low",
        "Medium",
        "High",
        "Jam"
    ],
    help="""
Low = Light Traffic

Medium = Moderate Traffic

High = Heavy Traffic

Jam = Traffic Jam
"""
)

order_type = st.sidebar.selectbox(
    "Order Type",
    [
        "Snack",
        "Meal",
        "Buffet",
        "Drinks"
    ],
    help="""
Type of food ordered.
"""
)

vehicle = st.sidebar.selectbox(
    "Vehicle",
    [
        "motorcycle",
        "scooter",
        "electric_scooter",
        "bicycle"
    ],
    help="""
Vehicle used for delivery.
"""
)

st.sidebar.write("---")

# ==========================================================
# RESTAURANT LOCATION
# ==========================================================

st.sidebar.subheader("📍 Restaurant Location")

restaurant_city = st.sidebar.selectbox(
    "Restaurant City",
    list(locations.keys())
)

restaurant_area = st.sidebar.selectbox(
    "Restaurant Area",
    list(locations[restaurant_city].keys())
)

res_lat, res_lon = locations[restaurant_city][restaurant_area]

st.sidebar.success(
    f"""
City : {restaurant_city}

Area : {restaurant_area}
"""
)

# ==========================================================
# DELIVERY LOCATION
# ==========================================================

st.sidebar.subheader("🏠 Delivery Location")

delivery_city = st.sidebar.selectbox(
    "Delivery City",
    list(locations.keys())
)

delivery_area = st.sidebar.selectbox(
    "Delivery Area",
    list(locations[delivery_city].keys())
)

del_lat, del_lon = locations[delivery_city][delivery_area]

st.sidebar.success(
    f"""
City : {delivery_city}

Area : {delivery_area}
"""
)

# ==========================================================
# ORDER DETAILS
# ==========================================================

st.sidebar.subheader("🕒 Order Details")

order_hour = st.sidebar.slider(
    "Order Hour",
    0,
    23,
    12,
    help="""
Hour when the customer placed the order.

Examples

08 = 8 AM

13 = 1 PM

18 = 6 PM

22 = 10 PM
"""
)

pickup_hour = st.sidebar.slider(
    "Pickup Hour",
    0,
    23,
    12,
    help="""
Hour when the restaurant handed the order to the delivery partner.
"""
)

day = st.sidebar.selectbox(
    "Day Of Week",
    [0, 1, 2, 3, 4, 5, 6],
    format_func=lambda x: [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ][x],
    help="Select the day the order was placed."
)

weekend = st.sidebar.selectbox(
    "Weekend",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes",
    help="""
No = Weekday

Yes = Saturday or Sunday
"""
)

st.sidebar.write("---")# ==========================================================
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