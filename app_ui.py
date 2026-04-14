import streamlit as st
import pandas as pd
import numpy as np
import folium
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("dataset/flood_dataset_classification.csv")

X = df.drop("occured", axis=1)
y = df["occured"]

# -------------------------------
# TRAIN MODEL
# -------------------------------
model = RandomForestClassifier()
model.fit(X, y)

# -------------------------------
# UI TITLE
# -------------------------------
st.title("🌍 Flood Prediction System")

st.write("Enter the details below:")

# -------------------------------
# USER INPUT
# -------------------------------
data = []

for col in X.columns:
    val = st.number_input(f"{col}", value=0.0)
    data.append(val)

# -------------------------------
# BUTTON ACTION
# -------------------------------
if st.button("Predict Flood Risk"):

    user_df = pd.DataFrame([data], columns=X.columns)

    result = model.predict(user_df)

    # -------------------------------
    # OUTPUT
    # -------------------------------
    if result[0] == 1:
        st.error("⚠️ FLOOD RISK AREA")

        lat = user_df["Latitude"][0]
        lon = user_df["Longitude"][0]

        # -------------------------------
        # FIXED MAP (IMPORTANT 🔥)
        # -------------------------------
        m = folium.Map(
            location=[lat, lon],
            zoom_start=10,
            tiles='OpenStreetMap'   # 👈 THIS LINE IMPORTANT
        )

        folium.Marker(
            [lat, lon],
            popup="Flood Risk Area",
            icon=folium.Icon(color="red")
        ).add_to(m)

        # SHOW MAP IN STREAMLIT
        st.components.v1.html(m._repr_html_(), height=500)

    else:
        st.success("✅ SAFE AREA - NO FLOOD RISK")