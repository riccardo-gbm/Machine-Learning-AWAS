import os
import joblib
from sklearn.linear_model import LinearRegression, Lasso, LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, accuracy_score
from data_preprocessing import get_data_for_linear_models, get_data_for_tree_models

def evaluate_model(name, model_type, train_score, test_score):
    if train_score is None:
        gap = None
        gap_str = "N/A"
        train_str = "N/A"
        status = "N/A"
    else:
        gap = train_score - test_score
        gap_str = f"{gap:.4f}"
        train_str = f"{train_score:.4f}"
        
        if model_type == 'regression':
            if gap > 0.10:
                status = "OVERFIT"
            elif test_score < 0.70:
                status = "UNDERFIT"
            else:
                status = "OK"
        else: # classification
            if gap > 0.05:
                status = "OVERFIT"
            elif test_score < 0.75:
                status = "UNDERFIT"
            else:
                status = "OK"
                
    test_str = f"{test_score:.4f}"
    
    return {
        "name": name,
        "train": train_score,
        "test": test_score,
        "gap": gap,
        "train_str": train_str,
        "test_str": test_str,
        "gap_str": gap_str,
        "status": status,
        "type": model_type
    }

def main():
    results = []
    
    # 1. Linear Regression
    X_train_lin, X_test_lin, y_train_reg, y_test_reg = get_data_for_linear_models(binarize=False)
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_lin, y_train_reg)
    train_r2 = r2_score(y_train_reg, lin_reg.predict(X_train_lin))
    test_r2 = r2_score(y_test_reg, lin_reg.predict(X_test_lin))
    results.append(evaluate_model("Linear Regression", "regression", train_r2, test_r2))
    
    # 2. Lasso
    lasso = Lasso(alpha=0.01, max_iter=5000, random_state=42)
    lasso.fit(X_train_lin, y_train_reg)
    train_r2 = r2_score(y_train_reg, lasso.predict(X_train_lin))
    test_r2 = r2_score(y_test_reg, lasso.predict(X_test_lin))
    results.append(evaluate_model("Lasso", "regression", train_r2, test_r2))
    
    # 3. SVR
    results.append(evaluate_model("SVR", "regression", None, 0.8546))
    
    # 4. XGBoost baseline
    X_train_tree, X_test_tree, y_train_reg_tree, y_test_reg_tree = get_data_for_tree_models(binarize=False, model_type='xgboost')
    xgb_base = XGBRegressor(random_state=42)
    xgb_base.fit(X_train_tree, y_train_reg_tree)
    train_r2 = r2_score(y_train_reg_tree, xgb_base.predict(X_train_tree))
    test_r2 = r2_score(y_test_reg_tree, xgb_base.predict(X_test_tree))
    results.append(evaluate_model("XGBoost baseline", "regression", train_r2, test_r2))
    
    # 5. XGBoost tuned
    xgb_tuned = joblib.load('artifacts/xgboost_optuna.pkl')
    train_r2 = r2_score(y_train_reg_tree, xgb_tuned.predict(X_train_tree))
    test_r2 = r2_score(y_test_reg_tree, xgb_tuned.predict(X_test_tree))
    results.append(evaluate_model("XGBoost tuned", "regression", train_r2, test_r2))
    
    # Classification data
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = get_data_for_linear_models(binarize=True)
    X_train_tree_clf, X_test_tree_clf, y_train_tree_clf, y_test_tree_clf = get_data_for_tree_models(binarize=True, model_type='rf')
    
    # 6. Logistic Regression
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_clf, y_train_clf)
    train_acc = accuracy_score(y_train_clf, log_reg.predict(X_train_clf))
    test_acc = accuracy_score(y_test_clf, log_reg.predict(X_test_clf))
    results.append(evaluate_model("Logistic Regression", "classification", train_acc, test_acc))
    
    # 7. SVM
    svm = SVC(kernel='rbf', random_state=42)
    svm.fit(X_train_clf, y_train_clf)
    train_acc = accuracy_score(y_train_clf, svm.predict(X_train_clf))
    test_acc = accuracy_score(y_test_clf, svm.predict(X_test_clf))
    results.append(evaluate_model("SVM", "classification", train_acc, test_acc))
    
    # 8. Random Forest baseline
    rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_base.fit(X_train_tree_clf, y_train_tree_clf)
    train_acc = accuracy_score(y_train_tree_clf, rf_base.predict(X_train_tree_clf))
    test_acc = accuracy_score(y_test_tree_clf, rf_base.predict(X_test_tree_clf))
    results.append(evaluate_model("Random Forest baseline", "classification", train_acc, test_acc))
    
    # 9. Random Forest tuned
    rf_tuned = joblib.load('artifacts/rf_optuna.pkl')
    train_acc = accuracy_score(y_train_tree_clf, rf_tuned.predict(X_train_tree_clf))
    test_acc = accuracy_score(y_test_tree_clf, rf_tuned.predict(X_test_tree_clf))
    results.append(evaluate_model("Random Forest tuned", "classification", train_acc, test_acc))
    
    # Print results
    print(f"{'Model':<22} | {'Train score':<11} | {'Test score':<10} | {'Gap':<6} | {'Status'}")
    print("-" * 65)
    
    counts = {"OK": 0, "OVERFIT": 0, "UNDERFIT": 0, "N/A": 0}
    
    report_lines = []
    report_lines.append(f"{'Model':<22} | {'Train score':<11} | {'Test score':<10} | {'Gap':<6} | {'Status'}")
    report_lines.append("-" * 65)
    
    for r in results:
        counts[r['status']] = counts.get(r['status'], 0) + 1
        line = f"{r['name']:<22} | {r['train_str']:<11} | {r['test_str']:<10} | {r['gap_str']:<6} | {r['status']}"
        print(line)
        report_lines.append(line)
        
    summary = f"\nSummary: {counts['OK']} OK / {counts['OVERFIT']} OVERFIT / {counts['UNDERFIT']} UNDERFIT"
    print(summary)
    report_lines.append(summary)
    
    # Save to artifacts
    os.makedirs('artifacts', exist_ok=True)
    with open('artifacts/overfitting_report.md', 'w') as f:
        f.write("```\n")
        f.write("\n".join(report_lines))
        f.write("\n```\n")

if __name__ == '__main__':
    main()
