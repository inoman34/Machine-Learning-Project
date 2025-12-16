from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle
import os
import logging
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)

# Loading model
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

model = None
scaler = None

print(f"\n{'='*70}")
print(f"STARTUP: Loading model and scaler")
print(f"{'='*70}")
print(f"BASE_DIR: {BASE_DIR}")
print(f"MODEL_PATH: {MODEL_PATH}")
print(f"SCALER_PATH: {SCALER_PATH}")

# Load model
try:
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
    else:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print(f"SUCCESS: Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"ERROR loading model: {e}")

# Load scaler
try:
    if not os.path.exists(SCALER_PATH):
        print(f"ERROR: Scaler file not found at {SCALER_PATH}")
    else:
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print(f"SUCCESS: Scaler loaded from {SCALER_PATH}")
except Exception as e:
    print(f"ERROR loading scaler: {e}")

print(f"Model loaded: {model is not None}")
print(f"Scaler loaded: {scaler is not None}")
print(f"{'='*70}\n")

# Logging setup
LOG_PATH = os.path.join(BASE_DIR, 'app.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()]
)

@app.before_request
def log_request_info():
    try:
        data = request.get_data(as_text=True)
    except Exception:
        data = ''
    logging.info(f"{request.method} {request.path} - data: {data}")

@app.route('/ping', methods=['GET'])
def ping():
    return 'OK', 200

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features_raw = request.form.get('feature', '')
    
    if not features_raw:
        return render_template('index.html', message=['No features provided. Enter comma-separated numbers.'])

    try:
        features_list = [float(x) for x in features_raw.split(',') if x.strip() != '']
    except ValueError:
        return render_template('index.html', message=['Invalid input. All values must be numbers separated by commas.'])

    # Validate feature count
    if len(features_list) != 30:
        return render_template('index.html', message=[f'Expected 30 features, got {len(features_list)}. Please provide exactly 30 comma-separated numbers.'])

    np_features = np.asarray(features_list, dtype=np.float32).reshape(1, -1)

    # Check model/scaler
    if model is None:
        return render_template('index.html', message=['Model not loaded. Run "python train_model.py" to generate it.'])
    if scaler is None:
        return render_template('index.html', message=['Scaler not loaded. Run "python train_model.py" to generate it.'])

    try:
        # 👉 SCALE INPUT BEFORE PREDICTING
        scaled_features = scaler.transform(np_features)
        pred = model.predict(scaled_features)
        logging.info(f"Prediction input shape: {np_features.shape}, scaled shape: {scaled_features.shape}, prediction: {pred[0]}")
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return render_template('index.html', message=[f'Prediction error: {str(e)}'])

    message = ['Cancerous' if pred[0] == 1 else 'Not Cancerous']
    logging.info(f"Prediction result: {message[0]}")
    return render_template('index.html', message=message)

if __name__ == '__main__':
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000/")
    app.run(host='127.0.0.1', port=5000, debug=True)
