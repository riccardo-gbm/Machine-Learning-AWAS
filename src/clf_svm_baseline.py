import os
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data_preprocessing import get_data_for_linear_models

def run_svm_baseline():
    print("Running SVM Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_linear_models(binarize=True)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    # Verify StandardScaler was applied
    std_devs = X_train.std(axis=0)
    is_scaled = np.allclose(std_devs, 1.0, atol=1e-2)
    print(f"Are features scaled (std ~= 1.0)? {'Yes' if is_scaled else 'No'}")
    
    model = SVC(kernel='rbf', random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1-score (weighted): {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("-" * 40)

if __name__ == "__main__":
    run_svm_baseline()
