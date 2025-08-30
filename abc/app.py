import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title="🌱 Biofuel Predictor", layout="wide")

st.title("🌱 Biofuel Energy Potential Predictor")
st.write("This app predicts **biofuel energy (GJ)** from agricultural waste using a trained model.")

# ---------------- Load Model ----------------
MODEL_PATH = "models/biofuel_model.joblib"
META_PATH = "models/metadata.json"

if not os.path.exists(MODEL_PATH):
    st.error("❌ No trained model found. Please run the Jupyter Notebook to train and save the model first.")
    st.stop()

# Load model + metadata
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    meta = json.load(f)

cat_cols = meta["categorical_features"]
num_cols = meta["numerical_features"]

# ---------------- Single Prediction ----------------
st.header("🔹 Single Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    state = st.text_input("State Name", "Maharashtra")
    district = st.text_input("District Name", "Pune")

with col2:
    season = st.text_input("Season", "Kharif")
    crop = st.text_input("Crop", "Sugarcane")

with col3:
    area = st.number_input("Area (hectares)", min_value=0.0, value=1000.0)
    production = st.number_input("Production (tonnes)", min_value=0.0, value=5000.0)

if st.button("Predict Biofuel Energy"):
    inp = pd.DataFrame([{
        "State_Name": state,
        "District_Name": district,
        "Season": season,
        "Crop": crop,
        "Area": area,
        "Production": production
    }])
    pred = model.predict(inp)[0]
    st.success(f"Estimated Biofuel Energy: **{pred:,.2f} GJ**")

# ---------------- Batch Prediction ----------------
st.header("📂 Batch Prediction from CSV")

st.write("Upload a CSV file with columns: `State_Name, District_Name, Season, Crop, Area, Production`")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    try:
        preds = model.predict(df[cat_cols + num_cols])
        df["Predicted_Energy_GJ"] = preds
        st.write("✅ Predictions complete. Preview below:")
        st.dataframe(df.head(20), use_container_width=True)

        # Download button
        csv_out = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions CSV", data=csv_out, file_name="predictions.csv", mime="text/csv")

    except Exception as e:
        st.error(f"Error: {e}")
