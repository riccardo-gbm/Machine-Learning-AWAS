"""
clustering_autoencoder_dbscan.py
================================
Runs DBSCAN clustering on the 8-dimensional autoencoder bottleneck embeddings
saved at ``artifacts/autoencoder_embeddings.npy``.

The hypothesis being tested: the non-linear compression performed by the
autoencoder may expose latent market segments that are invisible in the
original 30-dimensional standardised feature space, yielding better
cluster separability than the original DBSCAN run (silhouette = 0.2656).

No dataset reloading or rescaling is performed — the embeddings are used as-is.

Usage
-----
Run from the project root::

    python src/clustering_autoencoder_dbscan.py
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Ensure UTF-8 output on Windows cp1252 terminals.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Silhouette reference from the original tuned DBSCAN run on the full
# 30-dimensional standardised feature space (eps=2.0, min_samples=5).
ORIGINAL_DBSCAN_SILHOUETTE = 0.2656


def _run_dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> dict:
    """
    Fit DBSCAN and return a summary dict.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    eps : float
        Neighbourhood radius.
    min_samples : int
        Minimum samples per core point.

    Returns
    -------
    dict
        Keys: n_clusters, n_noise, silhouette (float or None).
    """
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    n_noise = int(np.sum(labels == -1))
    unique_clusters = set(labels) - {-1}
    n_clusters = len(unique_clusters)

    silhouette = None
    if n_clusters >= 2:
        mask = labels != -1
        if mask.sum() > n_clusters:
            silhouette = silhouette_score(X[mask], labels[mask])

    return {"n_clusters": n_clusters, "n_noise": n_noise, "silhouette": silhouette}


def run_autoencoder_dbscan() -> None:
    """
    Load autoencoder embeddings, generate a k-distance plot, and run DBSCAN.

    Steps
    -----
    1. Load ``artifacts/autoencoder_embeddings.npy`` (shape: 2716 × 8).
    2. Generate a 5-NN k-distance plot and save it; identify a candidate eps
       from the elbow.
    3. Run DBSCAN with the chosen eps.  If no valid clustering results, sweep
       eps ∈ {0.3, 0.5, 1.0} and report all results.
    4. Print a direct comparison against the original DBSCAN silhouette.
    """
    print("Running DBSCAN on Autoencoder Embeddings...")

    # ------------------------------------------------------------------
    # 1. Load embeddings
    # ------------------------------------------------------------------
    emb_path = os.path.join("artifacts", "autoencoder_embeddings.npy")
    X_emb = np.load(emb_path)
    print(f"Embeddings shape: {X_emb.shape}")

    # ------------------------------------------------------------------
    # 2. K-distance plot (k=5)
    # ------------------------------------------------------------------
    nbrs = NearestNeighbors(n_neighbors=5).fit(X_emb)
    distances, _ = nbrs.kneighbors(X_emb)
    k_distances = np.sort(distances[:, -1])

    os.makedirs("artifacts", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(k_distances)
    plt.title("Autoencoder DBSCAN — 5-NN K-Distance Plot")
    plt.xlabel("Points (sorted)")
    plt.ylabel("5th Nearest Neighbour Distance")
    plt.grid(True)
    plt.savefig(
        "artifacts/autoencoder_dbscan_kdistance.png", dpi=100, bbox_inches="tight"
    )
    plt.close()
    print("K-distance plot saved to artifacts/autoencoder_dbscan_kdistance.png")

    # ------------------------------------------------------------------
    # 3. Initial eps estimate from elbow (80th-percentile knee heuristic)
    # ------------------------------------------------------------------
    chosen_eps = float(np.percentile(k_distances, 80))
    chosen_eps = round(chosen_eps, 2)
    print(f"\nChosen eps from elbow heuristic: {chosen_eps}")

    result = _run_dbscan(X_emb, eps=chosen_eps)
    print(
        f"  eps={chosen_eps}: {result['n_clusters']} cluster(s), "
        f"{result['n_noise']} noise points, "
        f"Silhouette={result['silhouette']}"
    )

    # ------------------------------------------------------------------
    # If no valid result, sweep fallback eps values
    # ------------------------------------------------------------------
    best_result = result if result["silhouette"] is not None else None
    best_eps = chosen_eps

    if best_result is None:
        print(
            "\nNo valid clustering at chosen eps. Sweeping eps = 0.3, 0.5, 1.0 ..."
        )
        for eps_candidate in [0.3, 0.5, 1.0]:
            r = _run_dbscan(X_emb, eps=eps_candidate)
            sil_str = f"{r['silhouette']:.4f}" if r["silhouette"] is not None else "N/A"
            print(
                f"  eps={eps_candidate}: {r['n_clusters']} cluster(s), "
                f"{r['n_noise']} noise points, Silhouette={sil_str}"
            )
            if r["silhouette"] is not None:
                if best_result is None or r["silhouette"] > best_result["silhouette"]:
                    best_result = r
                    best_eps = eps_candidate

    # ------------------------------------------------------------------
    # 4. Comparison
    # ------------------------------------------------------------------
    print("\n--- Best Result ---")
    if best_result is None or best_result["silhouette"] is None:
        print(
            "No valid DBSCAN clustering found in autoencoder space "
            "(all points noise or single cluster across all eps values)."
        )
        print(
            f"Comparison: Original DBSCAN silhouette = {ORIGINAL_DBSCAN_SILHOUETTE} "
            f"(original space is preferable)."
        )
    else:
        sil = best_result["silhouette"]
        delta = sil - ORIGINAL_DBSCAN_SILHOUETTE
        direction = "BETTER" if delta > 0 else "WORSE"
        print(
            f"Best eps: {best_eps} | Clusters: {best_result['n_clusters']} | "
            f"Noise: {best_result['n_noise']} | Silhouette: {sil:.4f}"
        )
        print(
            f"\nComparison vs original DBSCAN (30-D space, silhouette={ORIGINAL_DBSCAN_SILHOUETTE}):"
        )
        print(
            f"  Autoencoder space silhouette = {sil:.4f} "
            f"({direction} by {abs(delta):.4f})"
        )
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
    run_autoencoder_dbscan()
