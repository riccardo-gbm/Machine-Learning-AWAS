import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data_preprocessing import get_data_for_linear_models

def run_logistic_baseline():
    print("Running Logistic Regression Baseline...")
    X_train, X_test, y_train, y_test = get_data_for_linear_models(binarize=True)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = LogisticRegression(max_iter=1000, random_state=42)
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
    run_logistic_baseline()
