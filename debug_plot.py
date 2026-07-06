import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
from train_model import load_dataset
from utils import prepare_features


df = load_dataset()
processed = prepare_features(df)
processed['Survived'] = df['Survived'] if 'Survived' in df.columns else df['survived']
plot_df = processed.copy()
plot_df['Survived'] = plot_df['Survived'].astype(int)
plot_df['Pclass'] = plot_df['Pclass'].astype(str)
plot_df['Sex'] = plot_df['Sex'].astype(str)
print(plot_df.dtypes)
print(plot_df[['Pclass','Survived','Sex']].head().to_string())
print(type(plot_df))
print(plot_df.columns.tolist())
print(plot_df['Pclass'].head().tolist())
print(plot_df['Survived'].head().tolist())
try:
    sns.countplot(data=plot_df, x='Pclass', hue='Survived')
    print('countplot ok')
except Exception as exc:
    import traceback
    traceback.print_exc()
