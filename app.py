import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import folium

# LOAD DATASET
df = pd.read_csv("dataset/flood_dataset_classification.csv")

# SPLIT DATA
X = df.drop("occured", axis=1)
y = df["occured"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# TRAIN MODEL
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model Ready ✅")

# USER INPUT
print("\n🌍 Enter Details:")

data = []
for col in X.columns:
    val = float(input(f"{col}: "))
    data.append(val)

user_df = pd.DataFrame([data], columns=X.columns)

# PREDICTION
result = model.predict(user_df)

if result[0] == 1:
    print("⚠️ FLOOD RISK AREA")

    lat = user_df["Latitude"][0]
    lon = user_df["Longitude"][0]

    m = folium.Map(location=[lat, lon], zoom_start=10)

    folium.Marker([lat, lon],
                  popup="Flood Risk",
                  icon=folium.Icon(color="red")).add_to(m)

    m.save("map.html")
    print("Map saved as map.html ✅")

else:
    print("✅ SAFE AREA")