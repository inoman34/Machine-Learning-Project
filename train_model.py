"""
Train and save the breast cancer prediction model with StandardScaler.
Run this once to generate models/model.pkl and models/scaler.pkl
"""
import os
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# paths
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'notebook and dataset', 'breast cancer.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

# ensure models directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Load and preprocess data
print(f"Loading data from: {DATA_PATH}")
breast = pd.read_csv(DATA_PATH)
print(f"Loaded shape: {breast.shape}")

# 2. Drop unnecessary columns (id, Unnamed: 32)
breast.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)
print(f"After dropping 'id' and 'Unnamed: 32', shape: {breast.shape}")

# 3. Encode diagnosis (target)
le = LabelEncoder()
breast['diagnosis'] = le.fit_transform(breast['diagnosis'])
print(f"Classes: {le.classes_}")

# 4. Split features and target
X = breast.drop('diagnosis', axis=1)
y = breast['diagnosis']
print(f"Features shape: {X.shape} (should be (N, 30))")

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Scale features and save scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Train logistic regression
print("Training Logistic Regression...")
model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

# 8. Evaluate
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")

# 9. Save model and scaler
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(model, f)
print(f"Model saved to: {MODEL_PATH}")

with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved to: {SCALER_PATH}")

print("\nDone! The app is ready to use.")
