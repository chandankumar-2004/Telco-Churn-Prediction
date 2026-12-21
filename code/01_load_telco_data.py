"""
Telco Customer Churn Data Loader
Downloads and prepares the famous Telco dataset for analysis
"""

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# --- 1. SETTINGS - Yaha apna password daal de ---
DB_USER = 'root'
DB_PASSWORD = 'chandan2004'  # <-- yaha apna MySQL password daal
DB_HOST = 'localhost'
DB_NAME = 'telco_churn_db'

def load_telco_data():
    """Load and clean Telco Customer Churn dataset"""

    # Pehle local file try karo, nahi to URL se
    try:
        df = pd.read_csv('Telco-Customer-Churn.csv')
        print("✓ Loaded from local file")
    except:
        try:
            df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
            print("✓ Loaded from local WA file")
        except:
            url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
            df = pd.read_csv(url)
            print("✓ Loaded from URL")

    print(f"✓ Loaded {len(df)} customer records")

    # TotalCharges me khaali jagah hai, usko number banao
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    df['is_churned'] = (df['Churn'] == 'Yes').astype(int)

    print(f"✓ Data cleaning complete")
    print(f"✓ Churn rate: {df['is_churned'].mean()*100:.1f}%")
    return df

def create_feature_matrix(df):
    """Create feature matrix for modeling"""

    feature_cols = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]

    X_df = df[feature_cols].copy()
    categorical_cols = X_df.select_dtypes(include=['object']).columns
    X_df_encoded = pd.get_dummies(X_df, columns=categorical_cols, drop_first=True)

    X = X_df_encoded
    y = df['is_churned']

    print(f"✓ Created feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y, list(X.columns)

def save_data_splits(X, y, feature_names):
    """Save train/test splits for model training"""

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Column naam ke saath save karo taaki baad me pata chale
    pd.DataFrame(X_train_scaled, columns=feature_names).to_csv('X_train_scaled.csv', index=False)
    pd.DataFrame(X_test_scaled, columns=feature_names).to_csv('X_test_scaled.csv', index=False)
    y_train.to_csv('y_train.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)

    with open('feature_names.txt', 'w') as f:
        for name in feature_names:
            f.write(name + '\n')

    print(f"✓ Saved train/test splits ({len(X_train)} train, {len(X_test)} test)")
    print(f"✓ Churn rate in training: {y_train.mean()*100:.1f}%")
    print(f"✓ Churn rate in test: {y_test.mean()*100:.1f}%")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def load_to_mysql(df):
    """Load cleaned data to MySQL - File 1 wali table se match karke"""

    # CSV ke naam -> Table ke naam (File 1 ke hisab se)
    df_db = pd.DataFrame()
    df_db['gender'] = df['gender']
    df_db['senior_citizen'] = df['SeniorCitizen']
    df_db['partner'] = df['Partner']
    df_db['dependents'] = df['Dependents']
    df_db['tenure'] = df['tenure']
    df_db['phoneservice'] = df['PhoneService']
    df_db['multiplelines'] = df['MultipleLines']
    df_db['internetservice'] = df['InternetService']
    df_db['onlinesecurity'] = df['OnlineSecurity']
    df_db['onlinebackup'] = df['OnlineBackup']
    # DeviceProtection teri table me nahi hai, isliye skip kiya
    df_db['technicalassistance'] = df['TechSupport']
    df_db['streamingtv'] = df['StreamingTV']
    df_db['streamingmovies'] = df['StreamingMovies']
    df_db['contract'] = df['Contract']
    df_db['paperlessbilling'] = df['PaperlessBilling']
    df_db['paymentmethod'] = df['PaymentMethod']
    df_db['monthlycharges'] = df['MonthlyCharges']
    df_db['totalcharges'] = df['TotalCharges']
    df_db['churn'] = df['Churn']

    engine = create_engine(f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}")

    # Purana data delete karke naya daalo
    with engine.connect() as conn:
        conn.exec_driver_sql("DELETE FROM customers")
        conn.commit()

    df_db.to_sql('customers', engine, if_exists='append', index=False)
    print(f"✓ Loaded {len(df_db)} rows to MySQL customers table")

if __name__ == "__main__":
    df = load_telco_data()
    X, y, feature_names = create_feature_matrix(df)
    X_train, X_test, y_train, y_test, scaler = save_data_splits(X, y, feature_names)
    load_to_mysql(df)

    df.to_csv('telco_customer_data.csv', index=False)
    print(f"\n✓ Full dataset saved to telco_customer_data.csv")