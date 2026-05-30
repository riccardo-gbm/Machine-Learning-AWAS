import os
import numpy as np
from sklearn.decomposition import PCA
from data_preprocessing import get_data_for_linear_models

def run_pca_baseline():
    print("Running PCA Baseline...")
    # Use binarize=False to match instructions, though y is ignored
    X_train, X_test, _, _ = get_data_for_linear_models(binarize=False)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = PCA(n_components=10, random_state=42)
    model.fit(X_train)
    
    evr = model.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    
    print("Explained Variance Ratio per component:")
    for i, var in enumerate(evr):
        print(f"PC{i+1}: {var:.4f}")
        
    print(f"Cumulative Explained Variance (first 10 components): {cum_evr[-1]:.4f}")
    
    # Check how many components are needed for 90% variance using a new PCA fit if needed
    full_pca = PCA(random_state=42)
    full_pca.fit(X_train)
    full_cum_evr = np.cumsum(full_pca.explained_variance_ratio_)
    
    n_components_90 = np.argmax(full_cum_evr >= 0.90) + 1
    print(f"Number of components needed to reach 90% explained variance: {n_components_90}")
    print("-" * 40)

if __name__ == "__main__":
    run_pca_baseline()
