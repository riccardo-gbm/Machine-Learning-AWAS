import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from data_preprocessing import get_data_for_tree_models

def main():
    print("Loading model and data...")
    model = joblib.load('artifacts/xgboost_optuna.pkl')
    _, X_test, _, _ = get_data_for_tree_models(binarize=False, model_type='xgboost')
    
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    os.makedirs('artifacts', exist_ok=True)
    
    # 1. Summary Bar Plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig('artifacts/shap_summary_bar.png', bbox_inches='tight')
    plt.clf()
    
    # 2. Summary Beeswarm Plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('artifacts/shap_summary_beeswarm.png', bbox_inches='tight')
    plt.clf()
    
    # 3. Dependence Plot for Distance
    plt.figure()
    shap.dependence_plot("Distance", shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('artifacts/shap_dependence_distance.png', bbox_inches='tight')
    plt.clf()
    
    # 4. Dependence Plot for Rooms
    plt.figure()
    shap.dependence_plot("Rooms", shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('artifacts/shap_dependence_rooms.png', bbox_inches='tight')
    plt.clf()
    
    # Top 10 Features
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.DataFrame({
        'Feature': X_test.columns,
        'Mean |SHAP|': mean_abs_shap
    }).sort_values('Mean |SHAP|', ascending=False).head(10)
    
    print("\nFeature                | Mean |SHAP|")
    print("-----------------------|------------")
    for _, row in feature_importance.iterrows():
        print(f"{row['Feature']:<22} | {row['Mean |SHAP|']:.4f}")
        
    print("\nInterpretation:")
    print("Geographic location—captured primarily by Suburb, CouncilArea, and Distance from the CBD—strongly drives house prices, with shorter distances and premium suburbs pushing prices up.")
    print("Physical property characteristics like Rooms and BuildingArea also significantly push prices upward as their values increase, indicating a strong premium for larger dwellings.")
    print("This means the Melbourne market heavily prioritizes 'location, location, location' first, but still highly values the physical size of the property within those geographic constraints.")

if __name__ == "__main__":
    main()
