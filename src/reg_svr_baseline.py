import os
import time
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from data_preprocessing import get_data_for_linear_models

def run_svr_baseline():
    print("Running SVR Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_linear_models(binarize=False)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    
    training_time = end_time - start_time
    
    y_pred = model.predict(X_test)
    score = r2_score(y_test, y_pred)
    
    print(f"Test R^2 Score: {score:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print("-" * 40)

if __name__ == "__main__":
    run_svr_baseline()
