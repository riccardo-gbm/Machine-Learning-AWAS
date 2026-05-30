import os
import optuna
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, f1_score
from data_preprocessing import get_data_for_tree_models

# Baseline Accuracy to compare against
BASELINE_ACC = 0.8999

def objective(trial, X_train, y_train):
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 600),
        'max_depth': trial.suggest_int('max_depth', 5, 40),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 15),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 6),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = RandomForestClassifier(**param)
    
    # 3-fold cross-validation on X_train only
    # scoring='accuracy' is the default for classifiers, but we explicitly state it
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
    
    # We want to maximize accuracy
    return scores.mean()

def run_rf_optuna():
    print("Starting Random Forest Optuna tuning...")
    X_train, X_test, y_train, y_test = get_data_for_tree_models(binarize=True, model_type='rf')
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    study = optuna.create_study(direction='maximize')
    
    # Define a callback to print progress every 10 trials
    def progress_callback(study, trial):
        if (trial.number + 1) % 10 == 0:
            print(f"Trial {trial.number + 1}/30 finished. Current best CV Accuracy: {study.best_value:.4f}")

    study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=30, callbacks=[progress_callback])
    
    print("-" * 40)
    print("Random Forest Tuning Complete")
    print("Best Parameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    
    best_cv_acc = study.best_value
    print(f"Best CV Accuracy: {best_cv_acc:.4f}")
    
    # Train final model on full X_train with best params
    best_params = study.best_params
    best_params['random_state'] = 42
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train, y_train)
    
    y_pred = final_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Final Test Accuracy: {test_acc:.4f}")
    print(f"Final Test F1-score (weighted): {test_f1:.4f}")
    
    # Compare
    diff = test_acc - BASELINE_ACC
    direction = "better" if diff > 0 else "worse"
    print(f"Comparison: {test_acc:.4f} vs Baseline {BASELINE_ACC} ({abs(diff):.4f} {direction})")
    
    # Save model
    os.makedirs('artifacts', exist_ok=True)
    model_path = os.path.join('artifacts', 'rf_optuna.pkl')
    joblib.dump(final_model, model_path)
    print(f"Saved tuned model to {model_path}")
    print("-" * 40)

if __name__ == "__main__":
    run_rf_optuna()
