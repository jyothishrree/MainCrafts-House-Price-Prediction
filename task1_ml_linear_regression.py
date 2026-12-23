# MainCrafts Internship - Task 1
# House Price Prediction using Linear Regression

# Step 1: Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("All libraries imported successfully!")
print("MainCrafts AI/ML Internship - Task 1")
# Step 2: Load California Housing Dataset

print("\nLoading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("\nDataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)
# Step 3: Exploratory Data Analysis

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nChecking Missing Values:")
print(df.isnull().sum())
# Step 4: Data Visualization

plt.figure(figsize=(8, 5))

plt.hist(df["MedHouseVal"], bins=30, edgecolor="black")

plt.title("Distribution of House Prices")
plt.xlabel("Median House Value (in $100,000)")
plt.ylabel("Number of Houses")

plt.savefig("house_price_distribution.png")
plt.show()
# Step 5: Split the Dataset

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Step 6: Train Linear Regression Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")
# Step 7: Make Predictions

y_pred = model.predict(X_test)

print("\nPredictions completed successfully!")
print("First 10 actual values:")
print(y_test.head(10).values)

print("\nFirst 10 predicted values:")
print(y_pred[:10])
# Step 8: Evaluate the Model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)
# Step 9: Actual vs Predicted Values

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.savefig("actual_vs_predicted.png")

plt.show()
# Step 10: Save the Trained Model

import pickle

with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
