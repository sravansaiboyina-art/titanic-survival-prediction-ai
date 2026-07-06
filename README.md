# Titanic Survival Prediction using Artificial Intelligence

## Overview
This project implements an end-to-end Titanic survival prediction application using Python, scikit-learn, Flask, and a modern responsive web interface. It is designed as a polished AI internship portfolio project that demonstrates data preprocessing, model training, evaluation, and deployment-ready web integration.

## Objectives
- Predict whether a Titanic passenger survived based on travel and personal details.
- Compare several machine learning classifiers and select the best performer.
- Deliver a professional web app with an attractive responsive UI.
- Provide beginner-friendly and production-oriented project structure.

## Features
- Data loading and preprocessing from the Titanic dataset.
- Exploratory visualizations including survival counts, class and gender comparisons, age/fare distributions, and correlation analysis.
- Training and comparison of multiple models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - SVM
  - KNN
  - Gradient Boosting
- Automatic selection of the best model based on accuracy.
- Flask-based prediction interface with input validation and polished UI.

## Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Flask
- HTML5
- CSS3
- JavaScript

## Dataset Information
The project uses the Titanic dataset, which contains passenger attributes such as class, sex, age, family size, fare, embarked port, and survival status.

## Project Structure
```text
titanic-survival-prediction-ai/
├── data/
│   └── titanic.csv
├── models/
│   └── titanic_model.pkl
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   ├── script.js
│   └── images/
├── train_model.py
├── app.py
├── utils.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation
1. Clone or open the project folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model:
   ```bash
   python train_model.py
   ```
4. Start the web app:
   ```bash
   python app.py
   ```
5. Open your browser at http://127.0.0.1:5000

## Usage
- Fill in the passenger information on the form.
- Click the prediction button.
- View the predicted survival status and confidence score.

## Model Performance
The project automatically compares and evaluates multiple classifiers. The best-performing model is saved as a joblib artifact in the models folder.

## Future Enhancements
- Add a user authentication layer.
- Deploy the app to Render or Railway.
- Add more advanced feature engineering and explainability charts.
- Support batch predictions.

## License
This project is intended for educational and portfolio purposes.

## Author
Designed as an AI internship submission project.
