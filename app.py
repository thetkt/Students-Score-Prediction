from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load model and columns
MODEL_PATH = "student_model.pkl"
COLUMNS_PATH = "model_columns.pkl"

if os.path.exists(MODEL_PATH) and os.path.exists(COLUMNS_PATH):
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
else:
    print("Model or columns file not found. Please run model.py first.")
    model = None
    model_columns = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not model:
        return "Model not loaded."

    try:
        # Get data from form
        data = request.form.to_dict()
        
        # Convert numeric fields
        # Weekly_Study_Hours might be passed as string, ensure it matches training type (int64)
        if "Weekly_Study_Hours" in data:
             data["Weekly_Study_Hours"] = int(data["Weekly_Study_Hours"])

        # Create DataFrame
        df_input = pd.DataFrame([data])

        # One-Hot Encode
        df_input = pd.get_dummies(df_input)

        # Reindex to match training columns, fill missing with 0
        df_input = df_input.reindex(columns=model_columns, fill_value=0)

        # Predict
        prediction = model.predict(df_input)[0]

        return render_template("index.html", prediction=prediction)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True, port=5000)
