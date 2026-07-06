import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils import get_feature_columns, prepare_features

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
STATIC_DIR = BASE_DIR / 'static' / 'images'

for path in [DATA_DIR, MODELS_DIR, STATIC_DIR]:
    path.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    csv_path = DATA_DIR / 'titanic.csv'
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return pd.read_csv(csv_path)

    try:
        import seaborn as sns

        df = sns.load_dataset('titanic')
    except Exception:
        df = pd.read_csv('https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv')

    df.to_csv(csv_path, index=False)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_features = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']
    categorical_features = ['Pclass', 'Sex', 'Embarked', 'Title', 'IsAlone', 'Deck', 'FareBin']

    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )


def evaluate_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> tuple[dict, Pipeline]:
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, solver='liblinear'),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_leaf=5),
        'Random Forest': RandomForestClassifier(n_estimators=250, random_state=42, max_depth=7, min_samples_leaf=2),
        'SVM': SVC(probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=8),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    }

    results = []
    for name, model in models.items():
        pipeline = Pipeline(
            steps=[('preprocessor', build_preprocessor()), ('classifier', model)]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)[:, 1]
        row = {
            'model': name,
            'accuracy': round(accuracy_score(y_test, preds), 4),
            'precision': round(precision_score(y_test, preds, zero_division=0), 4),
            'recall': round(recall_score(y_test, preds, zero_division=0), 4),
            'f1': round(f1_score(y_test, preds, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_test, probs), 4),
        }
        results.append(row)

    results_df = pd.DataFrame(results)
    best_row = results_df.sort_values('accuracy', ascending=False).iloc[0]
    best_model_name = best_row['model']
    best_model = None
    for name, model in models.items():
        if name == best_model_name:
            best_model = Pipeline(steps=[('preprocessor', build_preprocessor()), ('classifier', model)])
            break

    best_model.fit(X_train, y_train)
    return results_df.to_dict(orient='records'), best_model


def create_visualizations(df: pd.DataFrame) -> None:
    plot_df = df.copy()
    if 'Survived' in plot_df.columns:
        plot_df['Survived'] = plot_df['Survived'].astype(int)
    if 'Pclass' in plot_df.columns:
        plot_df['Pclass'] = plot_df['Pclass'].astype(str)
    if 'Sex' in plot_df.columns:
        plot_df['Sex'] = plot_df['Sex'].astype(str)

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x='Survived')
    plt.title('Survival Count')
    plt.savefig(STATIC_DIR / 'survival_count.png', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x='Sex', hue='Survived')
    plt.title('Gender vs Survival')
    plt.savefig(STATIC_DIR / 'gender_survival.png', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_df, x='Pclass', hue='Survived')
    plt.title('Passenger Class vs Survival')
    plt.savefig(STATIC_DIR / 'class_survival.png', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(plot_df['Age'].dropna(), kde=True, bins=20)
    plt.title('Age Distribution')
    plt.savefig(STATIC_DIR / 'age_distribution.png', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(plot_df['Fare'].dropna(), kde=True, bins=20)
    plt.title('Fare Distribution')
    plt.savefig(STATIC_DIR / 'fare_distribution.png', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(8, 6))
    corr = plot_df[['Age', 'SibSp', 'Parch', 'Fare', 'Survived']].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.savefig(STATIC_DIR / 'correlation_heatmap.png', bbox_inches='tight')
    plt.close()


def main() -> None:
    df = load_dataset()
    if 'Survived' not in df.columns and 'survived' not in df.columns:
        raise ValueError('The Titanic dataset must contain a Survived column.')

    target_series = df['Survived'] if 'Survived' in df.columns else df['survived']
    prepared = prepare_features(df)
    processed_df = prepared.copy()
    processed_df['Survived'] = target_series
    processed_df = processed_df.dropna(subset=['Survived'])

    X = processed_df[get_feature_columns()]
    y = processed_df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    create_visualizations(processed_df)
    results, best_model = evaluate_models(X_train, X_test, y_train, y_test)

    best_result = sorted(results, key=lambda x: x['accuracy'], reverse=True)[0]
    model_path = MODELS_DIR / 'titanic_model.pkl'
    artifact = {
        'model': best_model,
        'metrics': best_result,
        'model_name': best_result['model'],
    }
    joblib.dump(artifact, model_path)

    print('Training completed successfully.')
    print(f"Best model: {best_result['model']}")
    print(f"Accuracy: {best_result['accuracy']}")
    print(f"Model saved to: {model_path}")


if __name__ == '__main__':
    main()
