import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# 1 Load dataset
df = pd.read_csv("data/processed_fle_data.csv")


# 2 Select features
X = df[[
    "shift_hours",
    "worker_experience",
    "machine_utilization",
    "idle_time",
    "error_rate",
    "efficiency_score"
]]


# Target variable
y = df["units_produced"]


# 3 Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4 Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# 5 Train model
model.fit(X_train, y_train)


# 6 Predictions
predictions = model.predict(X_test)


# 7 Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model Performance")
print("MAE:", mae)
print("R2 Score:", r2)


# 8 Save model
pickle.dump(model, open("models/productivity_model.pkl", "wb"))

print("Model saved successfully")

import matplotlib.pyplot as plt

importance = model.feature_importances_
features = X.columns

plt.barh(features, importance)

plt.title("Feature Importance")

plt.show()
