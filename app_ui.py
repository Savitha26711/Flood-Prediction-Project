import streamlit as st
import pandas as pd
import folium
from sklearn.ensemble import RandomForestClassifier
from streamlit_folium import st_folium

# -------------------------------
# DATA
# -------------------------------
df = pd.read_csv("dataset/flood_dataset_classification.csv")

X = df.drop("occured", axis=1)
y = df["occured"]

# -------------------------------
# MODEL
# -------------------------------
model = RandomForestClassifier()
model.fit(X, y)

# -------------------------------
# UI
# -------------------------------
st.title("🌍 Flood Prediction System")

data = []

for col in X.columns:
    val = st.number_input(col, value=0.0)
    data.append(val)

# -------------------------------
# SESSION STATE (IMPORTANT 🔥)
# -------------------------------
if "show_map" not in st.session_state:
    st.session_state.show_map = False

if "risk" not in st.session_state:
    st.session_state.risk = False

# -------------------------------
# BUTTON
# -------------------------------
if st.button("🚨 Predict Flood Risk"):

    user_df = pd.DataFrame([data], columns=X.columns)
    result = model.predict(user_df)

    st.write("Prediction:", result[0])

    st.session_state.show_map = True
    st.session_state.risk = (result[0] == 1)

# -------------------------------
# SHOW RESULT STABLE
# -------------------------------
if st.session_state.show_map:

    if st.session_state.risk:
        st.error("⚠️ FLOOD RISK AREA")

        lat = 13.0827
        lon = 80.2707

        st.markdown("### 🗺️ Flood Map")

        m = folium.Map(location=[lat, lon], zoom_start=10)

        folium.Marker(
            [lat, lon],
            popup="Flood Risk Area",
            icon=folium.Icon(color="red")
        ).add_to(m)

        st_folium(m, width=700, height=500, key="map1")

    else:
        st.success("✅ SAFE AREA - NO FLOOD RISK")