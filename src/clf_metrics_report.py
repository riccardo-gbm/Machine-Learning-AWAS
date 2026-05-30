import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, f1_score, precision_score, recall_score
from data_preprocessing import get_data_for_linear_models, get_data_for_tree_models

def evaluate_model(name, model, X_train, y_train, X_test, y_test, is_fitted=False):
    if not is_fitted:
        model.fit(X_train, y_train)
        
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    y_prob_test = model.predict_proba(X_test)[:, 1]
    y_prob_train = model.predict_proba(X_train)[:, 1]
    
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    cm = confusion_matrix(y_test, y_pred_test)
    cr = classification_report(y_test, y_pred_test)
    roc_auc_test = roc_auc_score(y_test, y_prob_test)
    roc_auc_train = roc_auc_score(y_train, y_prob_train)
    
    precision = precision_score(y_test, y_pred_test)
    recall = recall_score(y_test, y_pred_test)
    f1 = f1_score(y_test, y_pred_test)
    
    output = f"=== {name} ===\n"
    output += f"Train Accuracy:  {train_acc:.4f}\n"
    output += f"Test Accuracy:   {test_acc:.4f}\n\n"
    output += f"Confusion Matrix (test set):\n{cm}\n\n"
    output += f"Classification Report (test set):\n{cr}\n"
    output += f"ROC-AUC Score train: {roc_auc_test:.4f}\n"
    output += f"ROC-AUC Score test: {roc_auc_train:.4f}\n"
    
    print(output)
    
    return {
        'name': name,
        'accuracy': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc_test': roc_auc_test,
        'roc_auc_train': roc_auc_train,
        'output': output 
    }

def main():
    X_train_lin, X_test_lin, y_train_lin, y_test_lin = get_data_for_linear_models(binarize=True)
    X_train_tree, X_test_tree, y_train_tree, y_test_tree = get_data_for_tree_models(binarize=True, model_type='rf')
    
    results = []
    full_report = "# Classification Metrics Report\n\n"
    
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    res = evaluate_model("Logistic Regression", lr, X_train_lin, y_train_lin, X_test_lin, y_test_lin)
    results.append(res)
    full_report += res['output'] + "\n"
    
    # SVM
    svm = SVC(kernel='rbf', random_state=42, probability=True)
    res = evaluate_model("SVM", svm, X_train_lin, y_train_lin, X_test_lin, y_test_lin)
    results.append(res)
    full_report += res['output'] + "\n"
    
    # Random Forest baseline
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    res = evaluate_model("Random Forest baseline", rf, X_train_tree, y_train_tree, X_test_tree, y_test_tree)
    results.append(res)
    full_report += res['output'] + "\n"
    
    # Random Forest tuned
    rf_tuned = joblib.load('artifacts/rf_optuna.pkl')
    res = evaluate_model("Random Forest tuned", rf_tuned, X_train_tree, y_train_tree, X_test_tree, y_test_tree, is_fitted=True)
    results.append(res)
    full_report += res['output'] + "\n"
    
    # Consolidated Table
    table = "Model                  | Accuracy | Precision | Recall | F1    | ROC-AUC-test | ROC-AUC-train\n"
    table += "-----------------------|----------|-----------|--------|-------|--------------|--------------\n"
    for r in results:
        table += f"{r['name']:<22} | {r['accuracy']:.4f}   | {r['precision']:.4f}    | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc_test']:.4f} | {r['roc_auc_train']:.4f}\n"
    
    print(table)
    full_report += "=== Consolidated Comparison ===\n\n" + table
    
    os.makedirs('artifacts', exist_ok=True)
    with open('artifacts/classification_metrics_report.md', 'w') as f:
        f.write(full_report)
    print("Saved report to artifacts/classification_metrics_report.md")

if __name__ == "__main__":
    main()
