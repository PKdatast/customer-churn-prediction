from flask import Flask, render_template, request
import joblib
import pandas as pd


app = Flask(__name__)

# Load model and feature list
model = joblib.load('churn_model.pkl')
features = joblib.load('model_features.pkl')




@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None

    if request.method == 'POST':
        input_data = []
        for f in features:
            input_data.append(float(request.form[f]))

        df = pd.DataFrame([input_data], columns=features)

        result = model.predict(df)[0]
        prob = model.predict_proba(df)[0][1]



        if result == 1:
            prediction = f"Customer WILL Churn ❌ (Probability: {prob*100:.2f}%)"
        else:
            prediction = f"Customer WILL Stay ✅ (Probability of Churn: {prob*100:.2f}%)"

    return render_template('index.html', features=features, prediction=prediction)

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, host="127.0.0.1", port=5000)

