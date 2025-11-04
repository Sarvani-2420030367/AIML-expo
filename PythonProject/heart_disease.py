# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("alzheimers_disease_data.csv")

# View first few rows
print("\nFirst 5 rows of dataset:\n", data.head())

# Show available columns (important!)
print("\nAvailable columns in dataset:\n", data.columns)

# Check for missing values
print("\nMissing values in each column:\n", data.isnull().sum())

# -------------------------------
# ✅ IMPORTANT STEP:
# Replace 'Diagnosis' with the actual target column from your dataset
# After you see the columns printed above, set target_column accordingly
# -------------------------------
target_column = "Diagnosis"   # CHANGE THIS to match your dataset

# Split features and target
X = data.drop(target_column, axis=1)
y = data[target_column]

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
