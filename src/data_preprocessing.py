import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from category_encoders import TargetEncoder
import joblib

ARTIFACTS_DIR = 'artifacts'
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def _common_preprocessing(df):
    """Parses dates, creates missingness indicators, and drops forbidden columns."""
    df = df.copy()
    
    # 1. Parse Date -> sale_year, sale_month. Drop original Date.
    df['Date'] = pd.to_datetime(df['Date'], format='%d/%m/%Y')
    df['sale_year'] = df['Date'].dt.year
    df['sale_month'] = df['Date'].dt.month
    df = df.drop(columns=['Date'])
    
    # 2. Drop Address, Bedroom2, Postcode
    df = df.drop(columns=['Address', 'Bedroom2', 'Postcode'])
    
    # 3. Create missingness indicators
    df['BuildingArea_was_null'] = df['BuildingArea'].isnull().astype(int)
    df['YearBuilt_was_null'] = df['YearBuilt'].isnull().astype(int)
    
    return df

def _extract_target(df, binarize):
    """Extracts and transforms the target variable."""
    if binarize:
        threshold = df['Price'].median()
        with open(os.path.join(ARTIFACTS_DIR, 'binarization_threshold.txt'), 'w') as f:
            f.write(str(threshold))
        y = (df['Price'] >= threshold).astype(int)
    else:
        y = np.log(df['Price'])
    return y

def get_data_for_linear_models(binarize=False):
    # Load data
    df = pd.read_csv('data/melb_data.csv')
    df = _common_preprocessing(df)
    
    y = _extract_target(df, binarize)
    X = df.drop(columns=['Price'])
    
    # 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Impute CouncilArea with mode (fit on train)
    council_imputer = SimpleImputer(strategy='most_frequent')
    X_train['CouncilArea'] = council_imputer.fit_transform(X_train[['CouncilArea']]).ravel()
    X_test['CouncilArea'] = council_imputer.transform(X_test[['CouncilArea']]).ravel()
    
    # Impute Car with median (fit on train)
    car_imputer = SimpleImputer(strategy='median')
    X_train['Car'] = car_imputer.fit_transform(X_train[['Car']]).ravel()
    X_test['Car'] = car_imputer.transform(X_test[['Car']]).ravel()
    
    # High-cardinality Target Encoding: Suburb, SellerG, CouncilArea
    high_card_cols = ['Suburb', 'SellerG', 'CouncilArea']
    target_encoder = TargetEncoder(cols=high_card_cols)
    X_train[high_card_cols] = target_encoder.fit_transform(X_train[high_card_cols], y_train)
    X_test[high_card_cols] = target_encoder.transform(X_test[high_card_cols])
    
    # Low-cardinality One-Hot Encoding: Type, Method, Regionname
    low_card_cols = ['Type', 'Method', 'Regionname']
    ohe = OneHotEncoder(drop='first', sparse_output=False)
    
    ohe_train = pd.DataFrame(ohe.fit_transform(X_train[low_card_cols]), index=X_train.index)
    ohe_train.columns = ohe.get_feature_names_out(low_card_cols)
    ohe_test = pd.DataFrame(ohe.transform(X_test[low_card_cols]), index=X_test.index)
    ohe_test.columns = ohe.get_feature_names_out(low_card_cols)
    
    X_train = pd.concat([X_train.drop(columns=low_card_cols), ohe_train], axis=1)
    X_test = pd.concat([X_test.drop(columns=low_card_cols), ohe_test], axis=1)
    
    # KNN Imputer for remaining numeric (BuildingArea, YearBuilt and anything else numeric)
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    knn_imputer = KNNImputer(n_neighbors=5)
    X_train[numeric_cols] = knn_imputer.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = knn_imputer.transform(X_test[numeric_cols])
    
    # StandardScaler
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    # Save artifacts
    joblib.dump(knn_imputer, os.path.join(ARTIFACTS_DIR, 'knn_imputer_linear.pkl'))
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, 'scaler_linear.pkl'))
    joblib.dump(target_encoder, os.path.join(ARTIFACTS_DIR, 'target_encoder_linear.pkl'))
    
    return X_train, X_test, y_train, y_test

def get_data_for_tree_models(binarize=False, model_type='xgboost'):
    df = pd.read_csv('data/melb_data.csv')
    df = _common_preprocessing(df)
    
    y = _extract_target(df, binarize)
    X = df.drop(columns=['Price'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Impute CouncilArea nulls with mode
    council_imputer = SimpleImputer(strategy='most_frequent')
    X_train['CouncilArea'] = council_imputer.fit_transform(X_train[['CouncilArea']]).ravel()
    X_test['CouncilArea'] = council_imputer.transform(X_test[['CouncilArea']]).ravel()
    
    # TargetEncoder to high-cardinality categoricals
    high_card_cols = ['Suburb', 'SellerG', 'CouncilArea']
    target_encoder = TargetEncoder(cols=high_card_cols)
    X_train[high_card_cols] = target_encoder.fit_transform(X_train[high_card_cols], y_train)
    X_test[high_card_cols] = target_encoder.transform(X_test[high_card_cols])
    
    # Apply OrdinalEncoder to low-cardinality categoricals ('Type', 'Method', 'Regionname')
    low_card_cols = ['Type', 'Method', 'Regionname']
    ordinal_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X_train[low_card_cols] = ordinal_encoder.fit_transform(X_train[low_card_cols])
    X_test[low_card_cols] = ordinal_encoder.transform(X_test[low_card_cols])
    
    if model_type == 'rf':
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        median_imputer = SimpleImputer(strategy='median')
        X_train[numeric_cols] = median_imputer.fit_transform(X_train[numeric_cols])
        X_test[numeric_cols] = median_imputer.transform(X_test[numeric_cols])
        joblib.dump(median_imputer, os.path.join(ARTIFACTS_DIR, 'median_imputer_trees_rf.pkl'))
        
    joblib.dump(ordinal_encoder, os.path.join(ARTIFACTS_DIR, 'ordinal_encoder_trees.pkl'))
    joblib.dump(target_encoder, os.path.join(ARTIFACTS_DIR, 'target_encoder_trees.pkl'))
    
    return X_train, X_test, y_train, y_test

def get_data_for_unsupervised_clustering():
    df = pd.read_csv('data/melb_data.csv')
    df = _common_preprocessing(df)
    
    # Drop Price entirely
    X = df.drop(columns=['Price'])
    
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
    
    # Impute CouncilArea nulls with mode
    council_imputer = SimpleImputer(strategy='most_frequent')
    X_train['CouncilArea'] = council_imputer.fit_transform(X_train[['CouncilArea']]).ravel()
    X_test['CouncilArea'] = council_imputer.transform(X_test[['CouncilArea']]).ravel()
    
    # Median impute all numeric nulls
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    median_imputer = SimpleImputer(strategy='median')
    X_train[numeric_cols] = median_imputer.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = median_imputer.transform(X_test[numeric_cols])
    
    # Frequency Encoding for high-cardinality categoricals
    high_card_cols = ['Suburb', 'SellerG', 'CouncilArea']
    for col in high_card_cols:
        freq_map = X_train[col].value_counts(normalize=True)
        X_train[col] = X_train[col].map(freq_map).fillna(0)
        X_test[col] = X_test[col].map(freq_map).fillna(0)
        
    # OneHotEncoder for low-cardinality
    low_card_cols = ['Type', 'Method', 'Regionname']
    ohe = OneHotEncoder(drop='first', sparse_output=False)
    
    ohe_train = pd.DataFrame(ohe.fit_transform(X_train[low_card_cols]), index=X_train.index)
    ohe_train.columns = ohe.get_feature_names_out(low_card_cols)
    ohe_test = pd.DataFrame(ohe.transform(X_test[low_card_cols]), index=X_test.index)
    ohe_test.columns = ohe.get_feature_names_out(low_card_cols)
    
    X_train = pd.concat([X_train.drop(columns=low_card_cols), ohe_train], axis=1)
    X_test = pd.concat([X_test.drop(columns=low_card_cols), ohe_test], axis=1)
    
    # Standard Scaler for all numeric columns
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, 'scaler_unsupervised.pkl'))
    joblib.dump(median_imputer, os.path.join(ARTIFACTS_DIR, 'median_imputer_unsupervised.pkl'))
    
    return X_train, X_test

def get_data_for_autoencoder():
    X_train, X_test = get_data_for_unsupervised_clustering()
    input_dim = X_train.shape[1]
    return X_train, X_test, input_dim
