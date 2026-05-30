import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data_preprocessing import get_data_for_tree_models

def run_rf_baseline():
    print("Running Random Forest Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_tree_models(binarize=True, model_type='rf')
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1-score (weighted): {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("Top 10 Feature Importances:")
    # Check if X_train is DataFrame to get column names
    feature_names = X_train.columns if hasattr(X_train, 'columns') else [f"Feature {i}" for i in range(X_train.shape[1])]
    for i in range(min(10, len(indices))):
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
        
    print("-" * 40)

if __name__ == "__main__":
    run_rf_baseline()
