import pandas as pd


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()

    for source, target in [('survived', 'Survived'), ('pclass', 'Pclass'), ('class', 'Pclass'), ('sex', 'Sex'), ('age', 'Age'), ('sibsp', 'SibSp'), ('parch', 'Parch'), ('fare', 'Fare'), ('embarked', 'Embarked'), ('name', 'Name'), ('cabin', 'Cabin'), ('ticket', 'Ticket')]:
        if source in normalized.columns:
            if target not in normalized.columns:
                normalized = normalized.rename(columns={source: target})
            else:
                normalized = normalized.drop(columns=[source])

    if 'Survived' not in normalized.columns and 'survived' in normalized.columns:
        normalized = normalized.rename(columns={'survived': 'Survived'})

    return normalized


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a cleaner Titanic feature set suitable for model training and inference."""
    df = _normalize_columns(df).copy()

    if 'Age' in df.columns:
        df['Age'] = df['Age'].fillna(df['Age'].median())
    else:
        df['Age'] = 29.0

    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    else:
        df['Fare'] = 0.0

    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    else:
        df['Embarked'] = 'S'

    if 'Cabin' in df.columns:
        df['Deck'] = df['Cabin'].fillna('Unknown').astype(str).str[0]
    else:
        df['Deck'] = 'Unknown'

    if 'Name' in df.columns:
        df['Title'] = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()
        df['Title'] = df['Title'].replace(
            ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'],
            'Rare',
        )
        df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
    else:
        df['Title'] = 'Unknown'

    if 'SibSp' in df.columns and 'Parch' in df.columns:
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    else:
        df['FamilySize'] = 1
        df['IsAlone'] = 1

    if 'Fare' in df.columns:
        try:
            df['FareBin'] = pd.qcut(df['Fare'], q=4, labels=['Low', 'Lower-Mid', 'Upper-Mid', 'High'], duplicates='drop')
        except ValueError:
            df['FareBin'] = pd.cut(df['Fare'], bins=4, labels=['Low', 'Lower-Mid', 'Upper-Mid', 'High'])
    else:
        df['FareBin'] = 'Low'

    if 'Pclass' in df.columns:
        df['Pclass'] = df['Pclass'].astype(str)
    else:
        df['Pclass'] = '3'

    return df

    return df


def get_feature_columns() -> list[str]:
    return [
        'Pclass',
        'Sex',
        'Age',
        'SibSp',
        'Parch',
        'Fare',
        'Embarked',
        'Title',
        'FamilySize',
        'IsAlone',
        'Deck',
        'FareBin',
    ]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the final feature matrix for training and prediction."""
    enriched = engineer_features(df)
    return enriched[get_feature_columns()]
