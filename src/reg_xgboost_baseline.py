import os
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error, r2_score
from data_preprocessing import get_data_for_tree_models

def run_xgboost_baseline():
    print("Running XGBoost Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_tree_models(binarize=False, model_type='xgboost')
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    # We use random_state=42 for reproducibility as per rules
    model = XGBRegressor(random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Test RMSE (log scale): {rmse:.4f}")
    print(f"XGBoost Test R\u00b2:       {r2:.4f}")
    print("-" * 40)

if __name__ == "__main__":
    run_xgboost_baseline()
