# crop_yield_predictor.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import pickle # Used to save and load the model

# --- 1. Create Dummy Data ---
# In a real project, you would load your 'crop_data.csv' here.
print("Creating dummy data...")
data = {
    'Rainfall': [800, 1200, 650, 950, 1500, 700, 1100, 1300, 600, 1400],
    'Temperature': [25, 30, 22, 28, 35, 23, 29, 32, 20, 33],
    'Yield': [15, 22, 12, 18, 30, 13, 20, 25, 11, 28] # Yield in tons/hectare
}
df = pd.DataFrame(data)

# --- 2. Define Features (X) and Target (y) ---
X = df[['Rainfall', 'Temperature']]
y = df['Yield']

# --- 3. Split Data ---
# Train on 80%, Test on 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training on {len(X_train)} samples.")

# --- 4. Train the Model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- 5. Evaluate (Optional but Recommended) ---
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Model Mean Squared Error on test set: {mse:.2f}")

# --- 6. Save the Model ---
# The 'wb' flag means 'write binary'
with open('crop_yield_model.pkl', 'wb') as file:
    pickle.dump(model, file)
    
print("Model trained and saved successfully as 'crop_yield_model.pkl'")