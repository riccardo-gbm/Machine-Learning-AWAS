"""
clustering_autoencoder_kmeans.py
=================================
Runs KMeans clustering on the 8-dimensional autoencoder bottleneck embeddings
saved at ``artifacts/autoencoder_embeddings.npy``.

The hypothesis being tested: the non-linear compression performed by the
autoencoder may expose latent market segments that are invisible in the
original 30-dimensional standardised feature space, yielding better
cluster separability than the original KMeans run (silhouette = 0.1235).

No dataset reloading or rescaling is performed — the embeddings are used as-is.

Usage
-----
Run from the project root::

    python src/clustering_autoencoder_kmeans.py
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Ensure UTF-8 output on Windows cp1252 terminals.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Silhouette reference from the original tuned KMeans run on the full
# 30-dimensional standardised feature space.
ORIGINAL_KMEANS_SILHOUETTE = 0.1235


def run_autoencoder_kmeans() -> None:
    """
    Load autoencoder embeddings and run a KMeans elbow / silhouette search.

    Steps
    -----
    1. Load ``artifacts/autoencoder_embeddings.npy`` (shape: 2716 × 8).
    2. Run KMeans for k ∈ {2, …, 10}, recording test inertia and silhouette.
    3. Save elbow and silhouette plots.
    4. Re-run KMeans with the optimal k (highest silhouette).
    5. Print a direct comparison against the original KMeans silhouette.
    """
    print("Running KMeans on Autoencoder Embeddings...")

    # ------------------------------------------------------------------
    # 1. Load embeddings
    # ------------------------------------------------------------------
    emb_path = os.path.join("artifacts", "autoencoder_embeddings.npy")
    X_emb = np.load(emb_path)
    print(f"Embeddings shape: {X_emb.shape}")

    # ------------------------------------------------------------------
    # 2. Sweep k = 2 … 10
    # ------------------------------------------------------------------
    k_range = range(2, 11)
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = model.fit_predict(X_emb)
        inertias.append(model.inertia_)
        try:
            score = silhouette_score(X_emb, labels)
        except ValueError:
            score = 0.0
        silhouettes.append(score)
        print(f"  k={k}: Inertia={model.inertia_:.2f}, Silhouette={score:.4f}")

    # ------------------------------------------------------------------
    # 3. Save plots
    # ------------------------------------------------------------------
    os.makedirs("artifacts", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), inertias, marker="o")
    plt.title("Autoencoder KMeans — Elbow Plot (Inertia)")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.savefig("artifacts/autoencoder_kmeans_elbow.png", dpi=100, bbox_inches="tight")
    plt.close()
    print("Elbow plot saved to artifacts/autoencoder_kmeans_elbow.png")

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), silhouettes, marker="o", color="green")
    plt.title("Autoencoder KMeans — Silhouette Score by k")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    plt.savefig(
        "artifacts/autoencoder_kmeans_silhouette.png", dpi=100, bbox_inches="tight"
    )
    plt.close()
    print("Silhouette plot saved to artifacts/autoencoder_kmeans_silhouette.png")

    # ------------------------------------------------------------------
    # 4. Final model with optimal k
    # ------------------------------------------------------------------
    optimal_idx = int(np.argmax(silhouettes))
    optimal_k = list(k_range)[optimal_idx]
    print(f"\nOptimal k (max silhouette): {optimal_k}")

    final_model = KMeans(n_clusters=optimal_k, random_state=42, n_init="auto")
    final_labels = final_model.fit_predict(X_emb)
    final_silhouette = silhouette_score(X_emb, final_labels)

    print(f"Final Inertia:         {final_model.inertia_:.4f}")
    print(f"Final Silhouette:      {final_silhouette:.4f}")

    # ------------------------------------------------------------------
    # 5. Comparison
    # ------------------------------------------------------------------
    delta = final_silhouette - ORIGINAL_KMEANS_SILHOUETTE
    direction = "BETTER" if delta > 0 else "WORSE"
    print(
        f"\nComparison vs original KMeans (30-D space, silhouette={ORIGINAL_KMEANS_SILHOUETTE}):"
    )
    print(
        f"  Autoencoder space silhouette = {final_silhouette:.4f} "
        f"({direction} by {abs(delta):.4f})"
    )
    cluster_sizes=np.bincount(final_labels)
    print("-" * 40)
    print("Tamaño de los grupos ")
    print(cluster_sizes)
    print("-" * 40)
    if delta > 0:
        print(
            "  Conclusion: The autoencoder latent space produces BETTER-separated "
            "clusters than the original feature space."
        )
    else:
        print(
            "  Conclusion: The autoencoder latent space does NOT produce better "
            "cluster separation than the original feature space."
        )

    print("-" * 40)


if __name__ == "__main__":
    run_autoencoder_kmeans()
