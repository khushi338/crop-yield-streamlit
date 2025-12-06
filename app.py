# app.py

import streamlit as st
import pickle
import numpy as np

# --- 1. Load the Trained Model ---
# The 'rb' flag means 'read binary'
try:
    with open('crop_yield_model.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("Error: Model file 'crop_yield_model.pkl' not found. Please run 'crop_yield_predictor.py' first.")
    st.stop()
    
# --- 2. Streamlit Web Interface Setup ---
st.set_page_config(page_title="Crop Yield Predictor", layout="centered")

st.title("🌾 Crop Yield Prediction App")
st.markdown("Use this tool to predict the estimated crop yield based on environmental factors.")

st.sidebar.header("Input Features")

# --- 3. User Input Fields ---
# Input for Rainfall
rainfall = st.sidebar.slider(
    'Rainfall (mm/year)', 
    min_value=500.0, 
    max_value=2000.0, 
    value=1000.0, 
    step=10.0
)

# Input for Temperature
temperature = st.sidebar.slider(
    'Average Temperature (°C)', 
    min_value=15.0, 
    max_value=40.0, 
    value=28.0, 
    step=0.5
)

# Display inputs in the main area (optional)
st.subheader("Current Input Parameters")
st.write(f"Rainfall: **{rainfall} mm/year**")
st.write(f"Temperature: **{temperature}°C**")

# --- 4. Prediction Logic ---
if st.button('Predict Yield'):
    # Prepare the input data for the model
    # Model expects a 2D array: [[Rainfall, Temperature]]
    features = np.array([[rainfall, temperature]])
    
    # Make the prediction
    prediction = model.predict(features)[0]
    
    # Ensure prediction is non-negative and format the output
    predicted_yield = max(0, prediction)
    
    # --- 5. Display Result ---
    st.subheader("Prediction Result")
    st.success(f"The predicted crop yield is: **{predicted_yield:.2f} tons/hectare**")
    
    # Add a simple explanation
    st.info("Note: This is a prediction based on a simplified model and dummy data. Real-world results may vary.")