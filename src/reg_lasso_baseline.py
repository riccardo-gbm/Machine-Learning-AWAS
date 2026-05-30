import os
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score
from data_preprocessing import get_data_for_linear_models

def run_lasso_baseline():
    print("Running Lasso Regression Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_linear_models(binarize=False)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = Lasso(alpha=0.01, max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)
    zeroed_coefs = np.sum(model.coef_ == 0)
    
    print(f"Test R^2 Score: {score:.4f}")
    print(f"Zeroed out coefficients: {zeroed_coefs}")
    
    linear_baseline = 0.7643
    if score > linear_baseline:
        print(f"Lasso R^2 is ABOVE the Linear Regression baseline ({linear_baseline}).")
    elif score < linear_baseline:
        print(f"Lasso R^2 is BELOW the Linear Regression baseline ({linear_baseline}).")
    else:
        print(f"Lasso R^2 is EXACTLY EQUAL to the Linear Regression baseline ({linear_baseline}).")
        
    print("-" * 40)

if __name__ == "__main__":
    run_lasso_baseline()
