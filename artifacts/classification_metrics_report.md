# Classification Metrics Report

=== Logistic Regression ===
Train Accuracy:  0.8826
Test Accuracy:   0.8825

Confusion Matrix (test set):
[[1203  163]
 [ 156 1194]]

Classification Report (test set):
              precision    recall  f1-score   support

           0       0.89      0.88      0.88      1366
           1       0.88      0.88      0.88      1350

    accuracy                           0.88      2716
   macro avg       0.88      0.88      0.88      2716
weighted avg       0.88      0.88      0.88      2716

ROC-AUC Score train: 0.9525
ROC-AUC Score test: 0.9541

=== SVM ===
Train Accuracy:  0.9055
Test Accuracy:   0.8914

Confusion Matrix (test set):
[[1220  146]
 [ 149 1201]]

Classification Report (test set):
              precision    recall  f1-score   support

           0       0.89      0.89      0.89      1366
           1       0.89      0.89      0.89      1350

    accuracy                           0.89      2716
   macro avg       0.89      0.89      0.89      2716
weighted avg       0.89      0.89      0.89      2716

ROC-AUC Score train: 0.9596
ROC-AUC Score test: 0.9697

=== Random Forest baseline ===
Train Accuracy:  1.0000
Test Accuracy:   0.8999

Confusion Matrix (test set):
[[1235  131]
 [ 141 1209]]

Classification Report (test set):
              precision    recall  f1-score   support

           0       0.90      0.90      0.90      1366
           1       0.90      0.90      0.90      1350

    accuracy                           0.90      2716
   macro avg       0.90      0.90      0.90      2716
weighted avg       0.90      0.90      0.90      2716

ROC-AUC Score train: 0.9669
ROC-AUC Score test: 1.0000

=== Random Forest tuned ===
Train Accuracy:  0.9988
Test Accuracy:   0.9021

Confusion Matrix (test set):
[[1238  128]
 [ 138 1212]]

Classification Report (test set):
              precision    recall  f1-score   support

           0       0.90      0.91      0.90      1366
           1       0.90      0.90      0.90      1350

    accuracy                           0.90      2716
   macro avg       0.90      0.90      0.90      2716
weighted avg       0.90      0.90      0.90      2716

ROC-AUC Score train: 0.9675
ROC-AUC Score test: 1.0000

=== Consolidated Comparison ===

Model                  | Accuracy | Precision | Recall | F1    | ROC-AUC-test | ROC-AUC-train
-----------------------|----------|-----------|--------|-------|--------------|--------------
Logistic Regression    | 0.8825   | 0.8799    | 0.8844 | 0.8822 | 0.9525 | 0.9541
SVM                    | 0.8914   | 0.8916    | 0.8896 | 0.8906 | 0.9596 | 0.9697
Random Forest baseline | 0.8999   | 0.9022    | 0.8956 | 0.8989 | 0.9669 | 1.0000
Random Forest tuned    | 0.9021   | 0.9045    | 0.8978 | 0.9011 | 0.9675 | 1.0000
