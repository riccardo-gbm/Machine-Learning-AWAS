```
Model                  | Train score | Test score | Gap    | Status
-----------------------------------------------------------------
Linear Regression      | 0.7729      | 0.7643     | 0.0085 | OK
Lasso                  | 0.7665      | 0.7676     | -0.0011 | OK
SVR                    | N/A         | 0.8546     | N/A    | N/A
XGBoost baseline       | 0.9616      | 0.8799     | 0.0817 | OK
XGBoost tuned          | 0.9283      | 0.8951     | 0.0332 | OK
Logistic Regression    | 0.8826      | 0.8825     | 0.0001 | OK
SVM                    | 0.9055      | 0.8914     | 0.0141 | OK
Random Forest baseline | 1.0000      | 0.8999     | 0.1001 | OVERFIT
Random Forest tuned    | 0.9988      | 0.9021     | 0.0967 | OVERFIT

Summary: 6 OK / 2 OVERFIT / 0 UNDERFIT
```
