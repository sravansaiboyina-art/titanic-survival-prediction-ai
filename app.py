import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from utils import prepare_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'titanic_model.pkl'

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError('The trained model is missing. Run python train_model.py first.')

artifact = joblib.load(MODEL_PATH)
model = artifact['model']
metrics = artifact['metrics']


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    status = None
    message = None
    error = None

    if request.method == 'POST':
        try:
            form_data = {
                'Pclass': int(request.form.get('pclass', 0)),
                'Sex': request.form.get('sex', 'male'),
                'Age': float(request.form.get('age', 0)),
                'SibSp': int(request.form.get('sibsp', 0)),
                'Parch': int(request.form.get('parch', 0)),
                'Fare': float(request.form.get('fare', 0)),
                'Embarked': request.form.get('embarked', 'S'),
                'Name': '',
                'Cabin': '',
                'Ticket': '',
            }
            if form_data['Age'] <= 0 or form_data['Fare'] < 0:
                raise ValueError('Please enter realistic age and fare values.')

            feature_frame = pd.DataFrame([form_data])
            feature_frame = prepare_features(feature_frame)
            probability = model.predict_proba(feature_frame)[0, 1]
            prediction = int(probability >= 0.5)
            confidence = round(probability * 100, 1)
            status = 'survived' if prediction == 1 else 'not-survived'
            message = 'The passenger is likely to survive.' if prediction == 1 else 'The passenger is likely not to survive.'
        except Exception as exc:
            error = str(exc)

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        status=status,
        message=message,
        error=error,
        model_accuracy=metrics['accuracy'],
        model_name=metrics['model'],
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
