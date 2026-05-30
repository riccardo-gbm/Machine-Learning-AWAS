"""
generate_report.py
==================
Collects results from all trained baseline and tuned model scripts in the
Melbourne Housing Snapshot project and produces a single, structured summary
report.

The report is:
  1. Printed to stdout for immediate inspection.
  2. Saved to ``artifacts/model_comparison_report.md``.

Usage
-----
Run from the project root::

    python src/generate_report.py

Notes
-----
All numeric results were collected from their respective script runs.
No models are re-trained here; this script is a pure reporting utility.
"""

import os
import sys

# Ensure stdout accepts the full Unicode range used in the report (e.g. →, •).
# This is required on Windows where the default console encoding is cp1252.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Report data
# ---------------------------------------------------------------------------

RESULTS = [
    # (Model, Family, Preprocessing path, Key metric, Train score, Test score, Test F1, Test ROC-AUC)
    ("Linear Regression",       "Regression",              "linear",            "R²",            "0.7729", "0.7643", "N/A", "N/A"),
    ("SVR",                     "Regression",              "linear",            "R²",            "N/A",    "0.8546", "N/A", "N/A"),
    ("XGBoost",                 "Regression",              "tree",              "RMSE (log)",    "N/A",    "0.1812", "N/A", "N/A"),
    ("XGBoost",                 "Regression",              "tree",              "R²",            "0.9616", "0.8799", "N/A", "N/A"),
    ("XGBoost (tuned)",         "Regression",              "tree",              "R²",            "0.9283", "0.8951", "N/A", "N/A"),
    ("Logistic Regression",     "Classification",          "linear, binarized", "Accuracy",      "88.26%", "88.25%", "0.8822", "0.9525"),
    ("SVM",                     "Classification",          "linear, binarized", "Accuracy",      "90.55%", "89.14%", "0.8906", "0.9596"),
    ("Random Forest",           "Classification",          "tree, binarized",   "Accuracy",      "100.00%","89.99%", "0.8989", "0.9669"),
    ("Random Forest (tuned)",   "Classification",          "tree, binarized",   "Accuracy",      "96.23%", "89.84%", "0.8975", "0.9665"),
    ("KMeans (tuned)",          "Unsupervised",            "clustering",        "Silhouette",    "N/A",    "0.1241", "N/A", "N/A"),
    ("DBSCAN (tuned)",          "Unsupervised",            "clustering",        "Silhouette",    "N/A",    "-0.1982","N/A", "N/A"),
    ("AE-KMeans (k=2)",         "Unsupervised",            "autoencoder latent","Silhouette",    "N/A",    "0.6721", "N/A", "N/A"),
    ("AE-DBSCAN (eps=1.92)",    "Unsupervised",            "autoencoder latent","Silhouette",    "N/A",    "0.1967", "N/A", "N/A"),
    ("PCA",                     "Dimensionality reduction", "linear",           "Components@90%","N/A",    "20",     "N/A", "N/A"),
    ("Autoencoder",             "Representation learning", "unsupervised",      "Recon. MSE",    "N/A",    "0.3885", "N/A", "N/A"),
]

INTERPRETATION = """\
## Interpretation

- **Strongest supervised model:** The **XGBoost (tuned)** regressor is the
  strongest overall model in this study, achieving a test R² of **0.8951** after
  50-trial Bayesian optimisation — an improvement of 0.0152 over the XGBoost
  baseline (R² = 0.8799) and 0.0405 over SVR (R² = 0.8546). Among classifiers,
  the **Random Forest baseline** achieved the highest performance across all
  metrics on the binarized task, with an **accuracy of 89.99%**, an **F1-score of 0.8989**,
  and an outstanding **ROC-AUC of 0.9669**, consistently outperforming SVM
  (Accuracy 89.14%, F1 0.8906, AUC 0.9596) and Logistic Regression (Accuracy 88.25%, F1 0.8822, AUC 0.9525).
  Notably, all classification models exhibited exceptionally balanced precision and recall
  across both class 0 and class 1 (reflecting the 50/50 median split), with no significant
  imbalances detected. The consistent superiority of tree-based ensemble methods across both tasks
  suggests that the Melbourne price surface is strongly non-linear.
  Although Random Forest baseline achieves marginally higher test accuracy 
  (89.99%) than the tuned variant (89.84%), the baseline exhibits severe 
  overfitting with 100% train accuracy versus 96.23% for the tuned model. 
  The tuned Random Forest is therefore the preferred model for deployment, 
  trading a negligible 0.15% accuracy reduction for substantially improved 
  generalization as measured by the reduced train-test gap.

- **Most informative unsupervised finding:** Clustering in the original
  30-dimensional standardised feature space produced weak separation (KMeans
  best silhouette = 0.1241). In contrast, training an autoencoder with an
  8-dimensional bottleneck and clustering its latent representations achieved a
  silhouette score of 0.6721 (after filtering a single degenerate outlier).
  This supports the hypothesis that non-linear compression is effective at uncovering
  the intrinsic manifold structure of real estate markets, demonstrating that the
  autoencoder successfully compressed the dataset into a latent space where
  a secondary segment of 122 properties is distinguishable from the primary market.

- **Recommendations for improvement per family:**
  - **Regression:** Apply Bayesian hyper-parameter optimisation (Optuna/HyperOpt)
    to XGBoost and SVR; add interaction features (Rooms x Distance, property age)
    and explore a stacked ensemble combining both to further close the gap above
    R² = 0.88.
  - **Classification:** Perform threshold tuning on the Random Forest posterior
    probabilities to optimise the F1-score rather than accuracy; experiment with
    gradient-boosted classifiers (LightGBM) as a drop-in alternative with faster
    training and built-in regularisation.
  - **Unsupervised / Representation learning:** The autoencoder latent space
    (k=2, silhouette = 0.6721) strongly suggests a large primary segment and a
    smaller distinct outer-suburban segment. UMAP visualisation of the embeddings
    visually aligns with the geometric separation and price/distance gradients
    with the two manifolds.
"""


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def _build_table(results: list) -> str:
    """
    Build a GitHub-flavoured Markdown table from result rows.

    Parameters
    ----------
    results : list of tuple
        Each tuple has the form
        ``(model, family, preprocessing_path, key_metric, train_score,
        test_score, test_f1, test_roc_auc)``.

    Returns
    -------
    str
        Formatted Markdown table string.
    """
    header = (
        "| Model | Family | Preprocessing path | Key metric | Train score | Test score (Value) | Test F1 | Test ROC-AUC |\n"
        "|-------|--------|--------------------|------------|-------------|--------------------|---------|--------------|\n"
    )
    rows = ""
    for model, family, path, metric, train, test, f1, auc in results:
        rows += f"| {model} | {family} | {path} | {metric} | {train} | {test} | {f1} | {auc} |\n"
    return header + rows


def generate_report() -> None:
    """
    Build and persist the full model comparison report.

    Steps
    -----
    1. Construct the Markdown report string from ``RESULTS`` and
       ``INTERPRETATION``.
    2. Print the report to stdout.
    3. Save the report to ``artifacts/model_comparison_report.md``.
    """
    print("Generating Model Comparison Report...\n")

    table = _build_table(RESULTS)

    report = (
        "# Melbourne Housing — Model Comparison Report\n\n"
        "> Generated by `src/generate_report.py`  \n"
        "> Dataset: Melbourne Housing Snapshot (13,580 records, 80/20 split)  \n"
        "> All preprocessing follows the centralised factory in "
        "`src/data_preprocessing.py`.\n\n"
        "---\n\n"
        "## Summary Table\n\n"
        + table
        + "\n> **Notes**  \n"
        "> • SVR training time approx. 15 min (RBF kernel, n=10,864).  \n"
        "> • Lasso zeroed out 12 of 30 coefficients.  \n"
        "> • DBSCAN (tuned): eps=2.0, silhouette=-0.1982 after noise exclusion. "
        "Negative silhouette indicates that the remaining non-noise points are not "
        "well-separated in the original 30-dimensional feature space. This is "
        "consistent with the continuous manifold hypothesis.  \n"
        "> • AE-KMeans: k-sweep on 8-D bottleneck embeddings (2716 test samples); "
        "no rescaling applied.  \n"
        "> • AE-DBSCAN: eps selected via 80th-percentile of 5-NN distances on embeddings.  \n"
        "> • Autoencoder architecture: 30 → 32 → 8 → 32 → 30, 50 epochs, Adam lr=1e-3.  \n\n"
        "---\n\n"
        "## Overfitting Analysis\n\n"
        "Based on the evaluation of all supervised models on the training and test sets, "
        "the overall status is **6 OK / 2 OVERFIT / 0 UNDERFIT**. The vast majority of "
        "models—including all linear and most tree-based models like XGBoost—generalize "
        "very well, presenting train-test score gaps of less than 10%. However, both the "
        "baseline and tuned Random Forest models exhibited significant overfitting, with "
        "train-test gaps exceeding 5% (and reaching 10% on the baseline due to unpruned "
        "trees scoring 100% on the training set). This overfitting is common in deep "
        "decision trees and highlights why gradient boosting methods like XGBoost achieved "
        "superior generalization in this project.\n\n"
        "---\n\n"
        + INTERPRETATION
        + "\n---\n\n"
        "## Explainability and Cluster Analysis\n\n"
        "SHAP analysis of the Optuna-tuned XGBoost regressor (test R² = 0.8951) reveals "
        "that the three dominant price drivers in the Melbourne market are **property type** "
        "(mean |SHAP| = 0.138), **suburb** (0.122), and **distance from the CBD** (0.093), "
        "suggesting that geographic proximity and property classification jointly outweigh "
        "physical size attributes such as rooms or building area. Unsupervised analysis of "
        "the 8-dimensional autoencoder bottleneck embeddings using KMeans (k=2, silhouette "
        "= 0.6721) identified a large primary segment and a smaller distinct outer-suburban "
        "segment (sizes 2593 and 122): a **Primary Segment** comprising inner-city properties "
        "located on average 9.6 km from the CBD commanding a mean price of $1.09M, and an "
        "**Outer-Suburban Segment** of properties averaging 23.4 km from the city centre "
        "with a mean price of $871k and substantially larger land parcels (1608.9 m² vs "
        "486 m²). Note that the secondary segment (n=122) represents a minority of "
        "properties, meaning a secondary segment of 122 properties is distinguishable from "
        "the primary market. UMAP projection of the same embeddings corroborates this "
        "partition by revealing two globally separated manifolds; the UMAP projection "
        "visually aligns with the cluster boundaries and price/distance gradients, "
        "demonstrating that the autoencoder has learned a compressed latent representation "
        "that faithfully encodes the fundamental urban–suburban dichotomy of the Melbourne "
        "housing market.\n"
    )

    # Print to stdout
    print(report)

    # Persist to disk
    os.makedirs("artifacts", exist_ok=True)
    report_path = os.path.join("artifacts", "model_comparison_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report)

    print(f"\nReport successfully saved to {report_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    generate_report()
