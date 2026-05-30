import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from data_preprocessing import get_data_for_linear_models

def run_linear_baseline():
    print("Running Linear Regression Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_linear_models(binarize=False)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)
    
    print(f"Test R^2 Score: {score:.4f}")
    print("-" * 40)

if __name__ == "__main__":
    run_linear_baseline()
