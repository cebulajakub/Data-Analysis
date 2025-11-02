import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

DATA_PATH = "data.csv"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def _make_onehot_encoder():
    try:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
    return ohe

def preprocess_data(df: pd.DataFrame, drop_id_col='Employee_ID', hire_date_col='Hire_Date', compute_tenure=True, ref_date=None):
    df = df.copy()

    # resigned -> 0/1
    if df['Resigned'].dtype == 'bool':
        df['Resigned'] = df['Resigned'].astype(int)
    else:
        df['Resigned'] = df['Resigned'].apply(lambda x: 1 if str(x).lower() in ['true','1','yes','y'] else 0)

    # parsowanie Hire_Date
    if hire_date_col in df.columns:
        df[hire_date_col] = pd.to_datetime(df[hire_date_col], errors='coerce')
        df['Hire_Year'] = df[hire_date_col].dt.year
        df['Hire_Month'] = df[hire_date_col].dt.month

        if compute_tenure:
            if ref_date is None:
                ref_date = pd.Timestamp.now()
            df['Tenure_Days'] = (ref_date - df[hire_date_col]).dt.days
            df['Tenure_Days'] = df['Tenure_Days'].fillna(0).astype(int)
            df['Tenure_Years'] = (df['Tenure_Days'] / 365.0).round(2)

    # niepotrzebne kolumny
    drop_cols = [drop_id_col] if drop_id_col in df.columns else []
    if hire_date_col in df.columns:
        drop_cols.append(hire_date_col)

    df_proc = df.drop(columns=drop_cols)
    X = df_proc.drop(columns=['Resigned'])
    y = df_proc['Resigned']

    # rozpoznanie kolumn
    cat_cols = [c for c in X.columns if X[c].dtype == 'object']
    num_cols = [c for c in X.columns if c not in cat_cols]

    # ColumnTransformer
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', _make_onehot_encoder())
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ], remainder='drop')

    return X, y, preprocessor, num_cols, cat_cols


def load_data(path):
    df = pd.read_csv(path)
    print(df.info())
    return df

def basic_eda(df):
    print("\nRozkład wartości w 'Resigned':")
    print(df['Resigned'].value_counts())

    sns.countplot(x='Resigned', data=df)
    plt.title('Rozkład: kto zrezygnował / kto został')
    plt.savefig(os.path.join(RESULTS_DIR, 'resigned_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close()

    print("\nŚrednia satysfakcji (Resigned=0/1):")
    print(df.groupby('Resigned')['Employee_Satisfaction_Score'].mean())
    print("\nŚrednia pensji (Resigned=0/1):")
    print(df.groupby('Resigned')['Monthly_Salary'].mean())

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        cmap='coolwarm',
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5
    )
    plt.title("Macierz korelacji (cechy numeryczne)")
    plt.savefig(os.path.join(RESULTS_DIR, 'correlation_matrix.png'), dpi=200, bbox_inches='tight')
    plt.close()



def main():
    df = load_data(DATA_PATH)
    basic_eda(df)

    # preprocessing
    X, y, preprocessor, num_cols, cat_cols = preprocess_data(df)
    X_processed = preprocessor.fit_transform(X)
    
    # DataFrame z nazwami kolumn
    if hasattr(preprocessor.named_transformers_['cat']['onehot'], 'get_feature_names_out'):
        cat_features = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(cat_cols)
    else:
        cat_features = cat_cols

    processed_df = pd.DataFrame(X_processed, columns=num_cols + list(cat_features))
    processed_df['Resigned'] = y.values
    
    print(processed_df.info())


    # split na trening/test
    X = processed_df.drop(columns=['Resigned'])
    y = processed_df['Resigned']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # model XGBClassifier
    model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    scale_pos_weight=9,  # 17998/2002 = 9
    random_state=42
    )
    
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nAccuracy na zbiorze testowym:", model.score(X_test, y_test))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    
if __name__ == "__main__":
    main()
