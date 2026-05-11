from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# load trained model
model = joblib.load("heart_model.pkl")

# homepage
@app.route('/')
def home():
    return render_template("index.html")


# prediction API
@app.route('/predict', methods=['POST'])
def predict():

    try:
        data = request.json

        features = np.array([
            data['age'],
            data['sex'],
            data['cp'],
            data['trestbps'],
            data['chol'],
            data['fbs'],
            data['restecg'],
            data['thalach'],
            data['exang'],
            data['oldpeak'],
            data['slope'],
            data['ca'],
            data['thal']
        ]).reshape(1,-1)

        prediction = model.predict(features)
        probability = model.predict_proba(features)

        risk_percent = round(probability[0][1]*100,2)

        if prediction == 1 or data['chol'] > 240 or data['trestbps'] > 140:
            result = "High Risk of Heart Disease"
        else:
            result = "Normal"

        return jsonify({
            "prediction": result,
            "risk_probability": str(risk_percent) + "%"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)