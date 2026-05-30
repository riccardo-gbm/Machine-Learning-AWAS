import os
import optuna
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from data_preprocessing import get_data_for_tree_models

# Baseline R^2 to compare against
BASELINE_R2 = 0.8799

def objective(trial, X_train, y_train):
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 800),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 5),
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = XGBRegressor(**param)
    
    # 3-fold cross-validation on X_train only
    # scoring='r2' returns R^2 scores
    scores = cross_val_score(model, X_train, y_train, cv=3, scoring='r2', n_jobs=-1)
    
    # We want to maximize R^2
    return scores.mean()

def run_xgboost_optuna():
    print("Starting XGBoost Optuna tuning...")
    X_train, X_test, y_train, y_test = get_data_for_tree_models(binarize=False, model_type='xgboost')
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    study = optuna.create_study(direction='maximize')
    
    # Define a callback to print progress every 10 trials
    def progress_callback(study, trial):
        if (trial.number + 1) % 10 == 0:
            print(f"Trial {trial.number + 1}/50 finished. Current best CV R\u00b2: {study.best_value:.4f}")

    study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=50, callbacks=[progress_callback])
    
    print("-" * 40)
    print("XGBoost Tuning Complete")
    print("Best Parameters:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    
    best_cv_r2 = study.best_value
    print(f"Best CV R\u00b2: {best_cv_r2:.4f}")
    
    # Train final model on full X_train with best params
    best_params = study.best_params
    best_params['random_state'] = 42
    final_model = XGBRegressor(**best_params)
    final_model.fit(X_train, y_train)
    
    y_pred = final_model.predict(X_test)
    test_r2 = r2_score(y_test, y_pred)
    
    print(f"Final Test R\u00b2: {test_r2:.4f}")
    
    # Compare
    diff = test_r2 - BASELINE_R2
    direction = "better" if diff > 0 else "worse"
    print(f"Comparison: {test_r2:.4f} vs Baseline {BASELINE_R2} ({abs(diff):.4f} {direction})")
    
    # Save model
    os.makedirs('artifacts', exist_ok=True)
    model_path = os.path.join('artifacts', 'xgboost_optuna.pkl')
    joblib.dump(final_model, model_path)
    print(f"Saved tuned model to {model_path}")
    print("-" * 40)

if __name__ == "__main__":
    run_xgboost_optuna()
