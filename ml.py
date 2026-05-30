import pandas as pd
from sklearn import linear_model
import numpy as np
from sklearn import svm
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN 
from sklearn.decomposition import PCA 
from sklearn.manifold import TSNE


file=r"C:\Users\ricar\Documents\TEC\PROJECTS\AWAS\data\melb_data.csv"
df=pd.read_csv(file)

print(df.columns)
# Quick exploratory data analysis
pd.set_option('display.max_rows', 200)

print('\nDataset shape:', df.shape)

# Summary of columns: dtype, non-null, nulls, unique values
summary = pd.DataFrame({
	'dtype': df.dtypes.astype(str),
	'non_null_count': df.count(),
	'null_count': df.shape[0] - df.count(),
	'unique_count': df.nunique(dropna=True)
})
print('\nColumn summary:')
print(summary)

# Numeric columns: basic statistics
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print('\nNumeric columns:', num_cols)
if num_cols:
	print('\nNumeric description:')
	print(df[num_cols].describe().T)

# Categorical / object columns: value counts (top 10)
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print('\nCategorical columns:', cat_cols)
for c in cat_cols:
	print(f"\nTop values for {c} (up to 10):")
	print(df[c].value_counts(dropna=False).head(10))

# For each column, show percent missing
missing_pct = (summary['null_count'] / df.shape[0] * 100).round(2)
print('\nMissing percentage per column:')
print(missing_pct)

# For subgroups: like Suburb, Regionname, SellerG, Method
for c in ['Suburb', 'Regionname', 'SellerG', 'Method']:
	if c in df.columns:
		vc = df[c].value_counts().head(20)
		print(f"\nTop 20 {c} values:")
		print(vc)

# Example correlations for numeric features
if len(num_cols) > 1:
	print('\nTop correlations (absolute) among numeric features:')
	corr = df[num_cols].corr().abs().unstack().sort_values(ascending=False)
	corr = corr[corr < 1].drop_duplicates().head(20)
	print(corr)

# Save a small summary CSV if desired
try:
	summary.to_csv('eda_summary.csv')
	print('\nSaved eda_summary.csv')
except Exception:
	pass