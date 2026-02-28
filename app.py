from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model ONCE
model = joblib.load("model.pickel")

@app.route("/")
def home():
    return render_template("doitonyourown.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    feature_order = [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope"
    ]

    features = np.array([data[f] for f in feature_order]).reshape(1, -1)

    prediction = model.predict(features)

    # OPTIONAL: generate heatmap (only if you already wrote this function)
    # generate_heatmap()

    return jsonify({
        "prediction": int(prediction[0]),
        "heatmap_url": "/static/heart_heatmap.png"
    })
if __name__ == "__main__":
    app.run(debug=True)