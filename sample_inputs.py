"""
Generate sample inputs from the breast cancer dataset for testing the web app.
Run this to see example feature sets and their expected predictions.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import os

# Load data
csv_path = os.path.join('notebook and dataset', 'breast cancer.csv')
df = pd.read_csv(csv_path)

# Drop unnecessary columns
df_features = df.drop(['id', 'diagnosis', 'Unnamed: 32'], axis=1)

# Get target
le = LabelEncoder()
y = le.fit_transform(df['diagnosis'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_features)

# Train model
model = LogisticRegression(max_iter=5000)
model.fit(X_scaled, y)

print("=" * 80)
print("SAMPLE INPUTS FOR BREAST CANCER PREDICTION WEB APP")
print("=" * 80)
print(f"\nDataset has {len(df_features.columns)} features (excluding 'id' and 'diagnosis')")
print(f"Total samples in dataset: {len(df)}")
print(f"Classes: {le.classes_} (0='M' = Malignant, 1='B' = Benign)\n")

# Get some diverse samples
print("\n" + "=" * 80)
print("SAMPLE 1: First patient (Malignant)")
print("=" * 80)
sample1_raw = df_features.iloc[0].values
sample1_pred = model.predict(X_scaled[0:1])[0]
print(f"Prediction: {'Cancerous' if sample1_pred == 1 else 'Not Cancerous'}")
print(f"Input (copy-paste this into the web app):")
print(",".join([str(round(x, 4)) for x in sample1_raw]))

print("\n" + "=" * 80)
print("SAMPLE 2: A benign case")
print("=" * 80)
# Find a benign case
benign_idx = [i for i, val in enumerate(y) if val == 0][0]
sample2_raw = df_features.iloc[benign_idx].values
sample2_pred = model.predict(X_scaled[benign_idx:benign_idx+1])[0]
print(f"Prediction: {'Cancerous' if sample2_pred == 1 else 'Not Cancerous'}")
print(f"Input (copy-paste this into the web app):")
print(",".join([str(round(x, 4)) for x in sample2_raw]))

print("\n" + "=" * 80)
print("SAMPLE 3: Another malignant case")
print("=" * 80)
# Find another malignant case
malignant_idx = [i for i, val in enumerate(y) if val == 1][50]  # Different from first
sample3_raw = df_features.iloc[malignant_idx].values
sample3_pred = model.predict(X_scaled[malignant_idx:malignant_idx+1])[0]
print(f"Prediction: {'Cancerous' if sample3_pred == 1 else 'Not Cancerous'}")
print(f"Input (copy-paste this into the web app):")
print(",".join([str(round(x, 4)) for x in sample3_raw]))

print("\n" + "=" * 80)
print("SAMPLE 4: Random benign case")
print("=" * 80)
benign_indices = [i for i, val in enumerate(y) if val == 0]
random_benign_idx = benign_indices[len(benign_indices) // 2]
sample4_raw = df_features.iloc[random_benign_idx].values
sample4_pred = model.predict(X_scaled[random_benign_idx:random_benign_idx+1])[0]
print(f"Prediction: {'Cancerous' if sample4_pred == 1 else 'Not Cancerous'}")
print(f"Input (copy-paste this into the web app):")
print(",".join([str(round(x, 4)) for x in sample4_raw]))

print("\n" + "=" * 80)
print("\nHow to use:")
print("1. Copy one of the sample inputs above")
print("2. Open http://127.0.0.1:5000 in your browser")
print("3. Paste the input into the text field")
print("4. Click 'Predict' to see the result")
print("=" * 80)
